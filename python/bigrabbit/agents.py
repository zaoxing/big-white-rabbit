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


def _claude(origin: str, model: str, ctx: int, key: str = "br") -> tuple[list[str], dict[str, str]]:
    env = {
        "ANTHROPIC_BASE_URL": origin, "ANTHROPIC_AUTH_TOKEN": key,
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


def _codex(origin: str, model: str, ctx: int, key: str = "br") -> tuple[list[str], dict[str, str]]:
    settings = {
        "model_provider": "bigrabbit",
        "model_providers.bigrabbit.name": "BigRabbit for Mac",
        "model_providers.bigrabbit.base_url": f"{origin}/v1",
        "model_providers.bigrabbit.wire_api": "responses",
        "model_providers.bigrabbit.env_key": "BR_API_KEY",
        "model_context_window": ctx,
    }
    argv = ["codex", "-m", model]
    for name, value in settings.items():
        argv += ["-c", f"{name}={json.dumps(value)}"]  # a JSON scalar is a TOML scalar
    return argv, {"BR_API_KEY": key}


def _opencode(origin: str, model: str, ctx: int, key: str = "br") -> tuple[list[str], dict[str, str]]:
    config = {
        "$schema": "https://opencode.ai/config.json",
        "provider": {"bigrabbit": {
            "npm": "@ai-sdk/openai-compatible", "name": "BigRabbit for Mac",
            "options": {"baseURL": f"{origin}/v1", "apiKey": key},
            "models": {model: {"name": model, "limit": {"context": ctx, "output": _max_output(ctx)}}},
        }},
        "model": f"bigrabbit/{model}",
    }
    return ["opencode"], {"OPENCODE_CONFIG_CONTENT": json.dumps(config)}


AGENTS: dict[str, Callable[..., tuple[list[str], dict[str, str]]]] = {
    "claude": _claude, "codex": _codex, "opencode": _opencode,
}


def _get(url: str, key: str | None = None) -> Any:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(request, timeout=5) as reply:
        return json.load(reply)


def launch(agent: str, server: str, extra: Sequence[str] = (), *, model: str | None = None,
           dry_run: bool = False) -> int:
    origin = server.rstrip("/").removesuffix("/v1")
    from .server.auth import resolve_api_key

    try:
        # The server's key, found where the server finds it: BR_API_KEY, else the
        # settings file the Mac app writes. None when the server checks no key.
        key = resolve_api_key()
    except ValueError as exc:
        print(f"br launch: {exc}", file=sys.stderr)
        return 2
    try:
        served = [m["id"] for m in _get(f"{origin}/v1/models", key)["data"]]
        ctx = int(_get(f"{origin}/v1/stats", key)["model"]["ctx"])
    except urllib.error.HTTPError as exc:
        if exc.code == 401:
            print(f"br launch: the server at {origin} asks for an API key and "
                  f"{'the one in BR_API_KEY or the settings file is not it' if key else 'none is set'}; "
                  "export BR_API_KEY=<its key>", file=sys.stderr)
        else:
            print(f"br launch: the server at {origin} answered {exc.code}", file=sys.stderr)
        return 1
    except (OSError, urllib.error.URLError, ValueError, KeyError) as exc:
        print(f"br launch: no server at {origin} ({exc}); start one with `br serve`", file=sys.stderr)
        return 1
    if model is None and served:
        model = served[0]
    if model not in served:
        print(f"br launch: the server does not serve {model!r}; it has: {', '.join(served) or 'nothing'}",
              file=sys.stderr)
        return 2
    argv, env = AGENTS[agent](origin, model, ctx, key or "br")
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
