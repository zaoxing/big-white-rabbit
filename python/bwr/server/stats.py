"""Server-wide request counters behind `/admin/api/stats`.

The macOS app's `StatsDTO` declares `total_tokens_served`, `total_requests`,
`avg_prefill_tps`, `avg_generation_tps` and friends as NON-optional. Swift
`Decodable` fails the whole value on one missing key, so a stats response
without them does not render a partial Status screen -- it renders none of
it. These counters exist to satisfy that contract with real numbers.

Scope and honesty
-----------------
Everything here lives in the serving process and starts at zero when it does.
bwr keeps no stats database, so "all time" cannot mean more than "since this
server started"; `snapshot()` says so in `persisted: False` rather than
implying a history it does not have. That is also why `clear()` and the
all-time clear behave identically -- there is only one set of numbers to
reset.

Timing splits prefill from decode at the FIRST token: the wait for token one
covers prompt processing, everything after it is generation. A prompt served
from the prefix cache does no prefill work at all, so it contributes tokens
to `total_cached_tokens` and no time to the prefill average -- averaging it
in would drag the reported prefill rate toward infinity on cache hits.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any


def _percentiles(seconds: list[float]) -> dict[str, float]:
    values = sorted(1000 * s for s in seconds)
    if not values:
        return {"count": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}

    def at(q: float) -> float:  # nearest rank: always a latency that happened
        return values[max(0, math.ceil(q * len(values)) - 1)]

    return {"count": len(values), "mean": sum(values) / len(values),
            "p50": at(0.50), "p95": at(0.95), "p99": at(0.99)}


def _engine_report(engine: Any) -> dict[str, Any]:
    """Live counters of one engine. Read from the event loop while the engine thread
    writes them: each is a single int or float, so a value may be one step old but
    never torn."""
    config = engine.config
    prefix = getattr(engine, "prefix_hits", None)
    if prefix is None:
        cache = {"tokens_saved": getattr(engine, "prefix_cache_tokens_saved", 0)}
    else:
        cache = {
            "hits": prefix, "partial_hits": engine.prefix_partial_hits,
            "misses": engine.prefix_misses, "tokens_saved": engine.prefix_hit_tokens,
            "entries": len(engine._prefix),
        }
    running = engine.n_in_flight
    monitor = getattr(engine, "_monitor", None)
    return {
        "backend": "mlx" if prefix is not None else "metal",
        # Tokens as the engine produces them, so a rate taken from two samples moves
        # during a long generation and not only when it ends.
        "output_tokens_total": engine.ctx.decode_calls,
        "running": running,
        "concurrency_limit": getattr(engine, "concurrency_limit", config.n_seq_max),
        "concurrency": getattr(engine, "concurrency_report", None),
        "prefix_cache": cache,
        "speculative": {
            "enabled": bool(config.speculative or config.mlx_mtp),
            "draft_tokens": getattr(engine, "spec_drafted", 0),
            "accepted_draft_tokens": getattr(engine, "spec_accepted", 0),
        },
        "safety": monitor.summary() if monitor is not None else None,
        "experts_on_disk": getattr(engine, "experts_on_disk", None),
    }


def _memory() -> dict[str, int] | None:
    try:
        import mlx.core as mx
    except ImportError:
        return None
    return {"active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory(),
            "cache_bytes": mx.get_cache_memory()}


def runtime_report(
    stats: ServerStats, *, engine: Any, model_name: str, pool: Any, config: Any,
) -> dict[str, Any]:
    """`GET /v1/stats`: BigRabbit's field names wherever the quantity exists here.

    What has no counterpart on unified memory (page pools, PCIe costs, per-rank bytes,
    CUDA graphs) is absent rather than reported as zero.
    """
    engines = {model_name: engine} if engine is not None else {}
    if pool is not None:
        engines = {mid: pool.engine_for(mid) for mid in pool.loaded_ids}
    reports = {mid: _engine_report(e) for mid, e in engines.items() if e is not None}
    snapshot = stats.snapshot()
    single = reports.get(model_name) if pool is None else None
    review = single["safety"] if single else None
    return {
        "instance_id": stats.instance_id,
        "sample_time_s": time.monotonic(),
        "uptime_s": int(time.time() - stats.started_at),
        "model": {"id": model_name, "ctx": config.n_ctx},
        "safety": review["mode"] if review else "off",
        "memory": _memory(),
        "requests": {
            "running": sum(r["running"] for r in reports.values()),
            "completed": snapshot["total_requests"],
            **stats.outcomes,
            "prompt_tokens_total": snapshot["total_prompt_tokens"],
            "cached_prompt_tokens_total": snapshot["total_cached_tokens"],
            "completion_tokens_total": snapshot["total_completion_tokens"],
        },
        "latency": stats.latency(),
        "engine": single,
        "engines": reports,
    }


@dataclass
class ServerStats:
    started_at: float = field(default_factory=time.time)

    total_requests: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cached_tokens: int = 0

    # Separate token/second pairs per phase: a global tokens/elapsed ratio
    # would mix a 4k-token prefill with a 20-token generation and report
    # neither.
    _prefill_tokens: int = 0
    _prefill_seconds: float = 0.0
    _decode_tokens: int = 0
    _decode_seconds: float = 0.0

    # Per-model totals, so the Usage screen can break the numbers down the
    # way it is built to. Same fields as the global counters; kept here
    # rather than derived later because a request knows which model served
    # it and nothing downstream does.
    _by_model: dict[str, dict[str, float]] = field(default_factory=dict, repr=False)

    # Latency of the latest finished requests: (seconds to first token, total).
    # Bounded, so a percentile describes recent service rather than all time.
    _latency: deque[tuple[float | None, float]] = field(
        default_factory=lambda: deque(maxlen=512), repr=False)
    outcomes: dict[str, int] = field(
        default_factory=lambda: {"successful": 0, "failed": 0, "cancelled": 0})
    instance_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        cached_tokens: int = 0,
        prefill_seconds: float | None = None,
        decode_seconds: float | None = None,
        model: str | None = None,
        outcome: str = "successful",
        ttft: float | None = None,
        elapsed: float | None = None,
    ) -> None:
        """Fold one finished request in. Never raises: a bad count must not
        fail the response that produced it."""
        with self._lock:
            self.total_requests += 1
            self.outcomes[outcome] = self.outcomes.get(outcome, 0) + 1
            if elapsed is not None:
                self._latency.append((ttft, elapsed))
            self.total_prompt_tokens += max(0, prompt_tokens)
            self.total_completion_tokens += max(0, completion_tokens)
            self.total_cached_tokens += max(0, cached_tokens)
            # A cached prompt did no prefill; see the module docstring.
            if prefill_seconds and prefill_seconds > 0 and cached_tokens <= 0:
                self._prefill_tokens += max(0, prompt_tokens)
                self._prefill_seconds += prefill_seconds
            if decode_seconds and decode_seconds > 0:
                self._decode_tokens += max(0, completion_tokens)
                self._decode_seconds += decode_seconds
            if model:
                m = self._by_model.setdefault(
                    model,
                    {"requests": 0, "prompt": 0, "completion": 0,
                     "cached": 0, "decode_tokens": 0, "decode_seconds": 0.0},
                )
                m["requests"] += 1
                m["prompt"] += max(0, prompt_tokens)
                m["completion"] += max(0, completion_tokens)
                m["cached"] += max(0, cached_tokens)
                if decode_seconds and decode_seconds > 0:
                    m["decode_tokens"] += max(0, completion_tokens)
                    m["decode_seconds"] += decode_seconds

    def clear(self) -> None:
        with self._lock:
            self.total_requests = 0
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0
            self.total_cached_tokens = 0
            self._prefill_tokens = 0
            self._prefill_seconds = 0.0
            self._decode_tokens = 0
            self._decode_seconds = 0.0
            self._by_model.clear()
            self._latency.clear()
            self.outcomes = dict.fromkeys(self.outcomes, 0)

    def latency(self) -> dict[str, dict[str, float]]:
        """`ttft_ms` and `e2e_ms` over the latest finished requests."""
        with self._lock:
            rows = list(self._latency)
        return {
            "ttft_ms": _percentiles([t for t, _ in rows if t is not None]),
            "e2e_ms": _percentiles([e for _, e in rows]),
        }

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            prompt = self.total_prompt_tokens
            cached = self.total_cached_tokens
            return {
                "total_requests": self.total_requests,
                "total_prompt_tokens": prompt,
                "total_completion_tokens": self.total_completion_tokens,
                "total_tokens_served": prompt + self.total_completion_tokens,
                "total_cached_tokens": cached,
                # Ratio of prompt tokens that never hit the model. Zero
                # prompt tokens means zero efficiency, not a division error.
                "cache_efficiency": (cached / prompt) if prompt else 0.0,
                "avg_prefill_tps": (
                    self._prefill_tokens / self._prefill_seconds
                    if self._prefill_seconds > 0 else 0.0
                ),
                "avg_generation_tps": (
                    self._decode_tokens / self._decode_seconds
                    if self._decode_seconds > 0 else 0.0
                ),
                "uptime_seconds": time.time() - self.started_at,
                # No stats database: these numbers begin at process start.
                "persisted": False,
            }

    def usage(self) -> dict[str, Any]:
        """`/admin/api/usage` in the shape UsageHistoryDTO decodes.

        `available` is True because the totals are real. `heatmap` is empty
        because they are not a TIME SERIES -- bwr records no per-day history,
        and inventing buckets would be worse than an empty chart beside
        correct totals.
        """
        def totals(requests: int, prompt: int, completion: int, cached: int,
                   decode_tokens: float, decode_seconds: float,
                   model_id: str | None) -> dict[str, Any]:
            return {
                "model_id": model_id,
                "requests": int(requests),
                "total_tokens": int(prompt + completion),
                "prompt_tokens": int(prompt),
                "completion_tokens": int(completion),
                "cached_tokens": int(cached),
                "generation_tps": (
                    decode_tokens / decode_seconds if decode_seconds > 0 else None
                ),
                "cache_efficiency": (cached / prompt) if prompt else 0.0,
            }

        with self._lock:
            return {
                "enabled": True,
                "available": True,
                # bwr admits every request it accepts; there is no queue it
                # can overflow, so nothing is ever dropped for capacity.
                "dropped_requests": 0,
                "totals": totals(
                    self.total_requests, self.total_prompt_tokens,
                    self.total_completion_tokens, self.total_cached_tokens,
                    self._decode_tokens, self._decode_seconds, None,
                ),
                "models": [
                    totals(m["requests"], m["prompt"], m["completion"],
                           m["cached"], m["decode_tokens"], m["decode_seconds"],
                           mid)
                    for mid, m in sorted(self._by_model.items())
                ],
                "heatmap": [],
            }
