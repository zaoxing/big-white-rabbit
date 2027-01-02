"""`br monitor`: a read-only live view of a running server, from `GET /v1/stats`.

Rates come from the difference between two samples of the same process, so they are what
the server did in between, not an average since it started. Plain ANSI, no dependency:
BigRabbit's version is a Textual app.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from typing import Any, TextIO

_BARS = "▁▂▃▄▅▆▇█"


def fetch(server: str, timeout: float = 5.0) -> dict[str, Any]:
    from .server.auth import resolve_api_key

    try:
        key = resolve_api_key()  # the server's key, when it has one (server/auth.py)
    except ValueError:
        key = None
    request = urllib.request.Request(f"{server.rstrip('/')}/v1/stats",
                                     headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def rates(before: dict[str, Any] | None, now: dict[str, Any]) -> dict[str, float] | None:
    """Tokens per second between two samples, or None across a restart."""
    if before is None or before["instance_id"] != now["instance_id"]:
        return None
    seconds = now["sample_time_s"] - before["sample_time_s"]
    if seconds <= 0:
        return None

    def output(sample: dict[str, Any]) -> dict[str, int]:
        return {mid: e["output_tokens_total"] for mid, e in sample["engines"].items()}

    # Per engine: a pool can evict one between samples, and a reloaded one restarts at 0.
    was, is_ = output(before), output(now)
    decoded = sum(max(0, n - was.get(mid, 0)) for mid, n in is_.items())
    prompt = now["requests"]["prompt_tokens_total"] - before["requests"]["prompt_tokens_total"]
    return {"output_tps": decoded / seconds, "prompt_tps": max(0, prompt) / seconds}


def spark(values: deque[float]) -> str:
    top = max(values, default=0)
    if top <= 0:
        return _BARS[0] * len(values)
    return "".join(_BARS[min(7, int(8 * v / top))] for v in values)


def _gib(n: float) -> str:
    return f"{n / (1 << 30):.1f} GiB"


def render(now: dict[str, Any], rate: dict[str, float] | None, history: deque[float]) -> str:
    req, lat = now["requests"], now["latency"]
    uptime = now["uptime_s"]
    lines = [
        (f"{now['model']['id']}  ctx {now['model']['ctx']}  "
         f"up {uptime // 3600}h{uptime // 60 % 60:02d}m  safety {now['safety']}"),
        "",
        f"output    {rate['output_tps']:8.1f} tok/s  {spark(history)}" if rate else "output         ... sampling",
        (f"requests  {req['running']} running, {req['completed']} done "
         f"({req['failed']} failed, {req['cancelled']} cancelled)"),
        f"ttft      p50 {lat['ttft_ms']['p50']:.0f} ms   p95 {lat['ttft_ms']['p95']:.0f} ms",
        f"latency   p50 {lat['e2e_ms']['p50'] / 1000:.1f} s   p95 {lat['e2e_ms']['p95'] / 1000:.1f} s",
    ]
    prompt = req["prompt_tokens_total"]
    if prompt:
        cached = req["cached_prompt_tokens_total"]
        lines.append(f"prompt    {prompt} tokens, {100 * cached / prompt:.0f}% from the prefix cache")
    if now["memory"]:
        m = now["memory"]
        lines.append(f"memory    {_gib(m['active_bytes'])} active, {_gib(m['peak_bytes'])} peak")
    for mid, e in now["engines"].items():
        line = f"{mid}  {e['backend']}  {e['running']}/{e['concurrency_limit']} slots"
        if e["speculative"]["draft_tokens"]:
            s = e["speculative"]
            line += f"  drafts accepted {100 * s['accepted_draft_tokens'] / s['draft_tokens']:.0f}%"
        if e["safety"]:
            r = e["safety"]["requests"]
            line += f"  reviewed {r['complete']} ({r['flagged']} flagged, {r['error']} stopped)"
        lines.append(line)
    return "\n".join(lines)


def run(server: str, interval: float, *, once: bool = False, as_json: bool = False,
        out: TextIO | None = None) -> int:
    out = out or sys.stdout
    before: dict[str, Any] | None = None
    history: deque[float] = deque(maxlen=40)
    live = out.isatty() and not once and not as_json
    try:
        while True:
            try:
                now = fetch(server)
            except (OSError, urllib.error.URLError, ValueError) as exc:
                print(f"br monitor: no statistics from {server}: {exc}", file=sys.stderr)
                return 1
            if once and before is None and not as_json:
                # One frame still needs two samples to have a rate in it.
                before = now
                time.sleep(interval)
                continue
            rate = rates(before, now)
            if rate:
                history.append(rate["output_tps"])
            if as_json:
                print(json.dumps({**now, "rates": rate}), file=out, flush=True)
            else:
                print(("\x1b[H\x1b[J" if live else "") + render(now, rate, history), file=out, flush=True)
            if once:
                return 0
            before = now
            time.sleep(interval)
    except KeyboardInterrupt:
        return 0
