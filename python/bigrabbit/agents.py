# Agent settings follow BigRabbit (python/bigrabbit/cli/launch.py, Apache-2.0); see
# NOTICE.
"""`br launch`: run a coding agent against a local server.

Everything is passed on the command line or in the child's environment. Nothing under
the agent's own config directory is written, so the user's normal setup is still there
the next time they start it without us.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

# A cloud key left in the environment would send the session to the cloud, silently.
CLOUD_KEYS = ("ANTHROPIC_API_KEY", "ANTHROPIC_OAUTH_TOKEN", "OPENAI_API_KEY")
INSTALL = {
    "claude": "npm install -g @anthropic-ai/claude-code",
    "codex": "npm install -g @openai/codex",
    "opencode": "brew install opencode",
}


def _max_output(ctx: int) -> int:
    """Agents size their compaction headroom from this, so it scales with the window."""
    return max(1, min(ctx // 4, 32768))


def _claude(origin: str, model: str, ctx: int) -> tuple[list[str], dict[str, str]]:
    env = {
        "ANTHROPIC_BASE_URL": origin, "ANTHROPIC_AUTH_TOKEN": "br",
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(_max_output(ctx)),
        # Its per-request header line would change the prompt every turn and defeat the
        # prefix cache.
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    }
    for name in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
                 "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"):
        env[name] = model
    return ["claude"], env


def _codex(origin: str, model: str, ctx: int) -> tuple[list[str], dict[str, str]]:
    settings = {
        "model_provider": "bigrabbit",
        "model_providers.bigrabbit.name": "BigRabbit for Mac",
        "model_providers.bigrabbit.base_url": f"{origin}/v1",
        "model_providers.bigrabbit.wire_api": "responses",
        "model_providers.bigrabbit.env_key": "BR_API_KEY",
        "model_context_window": ctx,
    }
    argv = ["codex", "-m", model]
    for key, value in settings.items():
        argv += ["-c", f"{key}={json.dumps(value)}"]  # a JSON scalar is a TOML scalar
    return argv, {"BR_API_KEY": "br"}


def _opencode(origin: str, model: str, ctx: int) -> tuple[list[str], dict[str, str]]:
    config = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {"bigrabbit": {
            "npm": "@ai-sdk/openai-compatible", "name": "BigRabbit for Mac",
            "options": {"baseURL": f"{origin}/v1"},
            "models": {model: {"name": model, "limit": {"context": ctx, "output": _max_output(ctx)}}},
        }},
        "model": f"bigrabbit/{model}",
    }
    return ["opencode"], {"OPENCODE_CONFIG_CONTENT": json.dumps(config)}


AGENTS: dict[str, Callable[[str, str, int], tuple[list[str], dict[str, str]]]] = {
    "claude": _claude, "codex": _codex, "opencode": _opencode,
}


def _get(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=5) as reply:
        return json.load(reply)


def launch(agent: str, server: str, extra: Sequence[str] = (), *, model: str | None = None,
           dry_run: bool = False) -> int:
    origin = server.rstrip("/").removesuffix("/v1")
    try:
        served = [m["id"] for m in _get(f"{origin}/v1/models")["data"]]
        ctx = int(_get(f"{origin}/v1/stats")["model"]["ctx"])
    except (OSError, urllib.error.URLError, ValueError, KeyError) as exc:
        print(f"br launch: no server at {origin} ({exc}); start one with `br serve`", file=sys.stderr)
        return 1
    if model is None and served:
        model = served[0]
    if model not in served:
        print(f"br launch: the server does not serve {model!r}; it has: {', '.join(served) or 'nothing'}",
              file=sys.stderr)
        return 2
    argv, env = AGENTS[agent](origin, model, ctx)
    argv += extra
    removed = [k for k in CLOUD_KEYS if k in os.environ]
    if dry_run:
        for key in removed:
            print(f"unset {key}")
        for key, value in env.items():
            print(f"export {key}={shlex.quote(value)}")
        print(shlex.join(argv))
        return 0
    if shutil.which(argv[0]) is None:
        print(f"br launch: {argv[0]} is not installed; try: {INSTALL[agent]}", file=sys.stderr)
        return 1
    child = {k: v for k, v in os.environ.items() if k not in CLOUD_KEYS} | env
    os.execvpe(argv[0], argv, child)
