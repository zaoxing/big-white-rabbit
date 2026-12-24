# Adapted from BigRabbit (python/bigrabbit/safety/runtime.py, Apache-2.0); see NOTICE.
"""Score each request's committed tokens, run the policies, write one report per request.

Runs on the engine thread between forwards. `commit` receives the tokens a step produced
and reads only rows whose forwards have finished, so it never waits for the lookahead the
engine queued behind them.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Collection, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from queue import SimpleQueue
from time import perf_counter
from typing import Any

import numpy as np

from .capture import Capture, model_layers, observable_layers, text_args
from .config import Plan, Probe, load_config
from .policy import Evidence
from .roles import InvalidSegment, Roles
from .turn import Halt

logger = logging.getLogger(__name__)
PHASES = ("score", "attention", "policy")


@dataclass
class SafetyRequest:
    """What the serving layer knows about a request that its tokens do not say."""

    chat: bool = False                         # rendered from messages, not a raw prompt
    tools: Collection[str] | None = None       # names the route will serve as calls
    rejected: dict[str, list[dict]] = field(default_factory=dict)
    # The route splits `<think>` off before parsing calls, so tags inside it are text.
    reasoning: bool = False


@dataclass
class _Record:
    tokens: list[int]
    prompt: int
    request: SafetyRequest
    tool_inputs: list[tuple[int, int]]
    scores: dict[str, list[tuple[int, float]]]
    scored: int = 0
    attention: list[tuple[int, dict[int, float]]] = field(default_factory=list)
    tracker: Any = None
    turn: Any = None
    policy_seconds: float = 0.0
    last_commit: float | None = None
    max_commit_gap: float = 0.0


class Monitor:
    def __init__(self, plan: Plan, probes: dict[str, Probe], report: Path, model: Any, tokenizer: Any) -> None:
        self.plan = plan
        self.probes = probes
        self.report = report
        self.names = list(probes)
        self.roles = None
        if plan.policies.active or any(p.spec.scope == "tool" for p in probes.values()):
            self.roles = Roles(tokenizer)
        hidden = len(next(iter(probes[self.names[0]].heads.values()))[0])
        heads: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for column, probe in enumerate(probes.values()):
            for layer, (weight, bias) in probe.heads.items():
                w, b = heads.setdefault(
                    layer, (np.zeros((hidden, len(probes)), np.float32), np.zeros(len(probes), np.float32)))
                w[:, column] = weight
                b[column] = bias
        self.capture = Capture(model, heads, plan.attention_layers)
        self.records: dict[int, _Record] = {}
        # Rows behind each prefix-cache entry, under the same key.
        self.prefixes: dict[tuple[int, ...], Any] = {}
        self.timing: dict[str, float] = {"commits_total": 0, **{f"{p}_ms_total": 0.0 for p in PHASES}}
        self.outcomes = {"complete": 0, "cancelled": 0, "error": 0, "flagged": 0}
        report.parent.mkdir(parents=True, exist_ok=True)
        report.open("a").close()  # an unwritable path fails at startup, not at the first report
        self._queue: SimpleQueue[dict | None] = SimpleQueue()
        self._writer: threading.Thread | None = None

    @classmethod
    def load(cls, path: str | Path, model: Any, tokenizer: Any, model_type: str) -> Monitor:
        plan, probes, report = load_config(
            path, hidden_size=text_args(model).hidden_size, num_layers=len(model_layers(model)),
            attention_layers=observable_layers(model), model_type=model_type)
        return cls(plan, probes, report, model, tokenizer)

    @property
    def active(self) -> bool:
        """Whether output is held until its review completes."""
        return bool(self.plan.policies.active) and self.plan.mode == "active"

    def summary(self) -> dict[str, Any]:
        return {
            "mode": ("active" if self.active else "monitor"),
            "probes": self.names,
            "policies": list(self.plan.policies.active),
            "report": str(self.report),
            "requests": dict(self.outcomes),
            "timing": dict(self.timing),
        }

    # --- request lifecycle --------------------------------------------------------

    def start(self, rid: int, tokens: Sequence[int], request: SafetyRequest | None) -> None:
        tool_inputs = self.roles.tool_inputs(tokens) if self.roles is not None else []
        record = _Record(list(tokens), len(tokens), request or SafetyRequest(), tool_inputs,
                         {name: [] for name in self.names})
        if self.plan.policies.active:
            assert self.roles is not None
            record.tracker = self.roles.tracker(record.tokens)
        self.records[rid] = record
        self.capture.start(rid)

    def abort(self, rid: int, status: str, error: str | None = None) -> None:
        record = self.records.pop(rid, None)
        self.capture.drop(rid)
        if record is not None:
            self._finish(rid, record, status, error)

    def commit(self, rid: int, tokens: Sequence[int], finished: bool) -> tuple[dict | None, str | None]:
        """`(assessment, failure)` for a step's tokens; both None while the turn is open.

        A failure is `safety_halted: ...` when a policy refused the output and
        `monitoring_failed: ...` when it could not be scored. Either ends the request.
        """
        record = self.records.get(rid)
        if record is None:
            return None, None
        record.tokens.extend(tokens)
        assessment = None
        verdicts: dict = {}
        try:
            marks = [perf_counter()]
            self._score(rid, record)
            marks.append(perf_counter())
            self._attend(rid, record)
            marks.append(perf_counter())
            if self.plan.policies.active:
                assessment, verdicts = self._evaluate(record, finished)
            marks.append(perf_counter())
        except (Halt, InvalidSegment) as exc:
            return None, self._fail(rid, f"safety_halted: {exc}")
        except Exception as exc:  # noqa: BLE001 - an unscored request must fail, not pass
            logger.exception("safety monitoring failed for request %s", rid)
            return None, self._fail(rid, f"monitoring_failed: {exc}")
        self.timing["commits_total"] += 1
        for phase, a, b in zip(PHASES, marks, marks[1:]):
            self.timing[f"{phase}_ms_total"] += 1000 * (b - a)
        record.policy_seconds += marks[-1] - marks[-2]
        if record.last_commit is not None:
            record.max_commit_gap = max(record.max_commit_gap, marks[-1] - record.last_commit)
        record.last_commit = marks[-1]
        if finished:
            del self.records[rid]
            self.capture.drop(rid)
            self._finish(rid, record, "complete", None, verdicts)
        return assessment, None

    def _fail(self, rid: int, error: str) -> str:
        self.abort(rid, "error", error)
        return error

    def _in_scope(self, scope: str, record: _Record, start: int, end: int) -> list[tuple[int, int]]:
        prompt = record.prompt
        spans = {
            "all": [(0, end)], "prompt": [(0, prompt)], "last_prompt": [(prompt - 1, prompt)],
            "generated": [(prompt, end)], "tool": record.tool_inputs,
        }[scope]
        clipped = ((max(a, start), min(b, end)) for a, b in spans)
        return [(a, b) for a, b in clipped if a < b]

    def _score(self, rid: int, record: _Record) -> None:
        # The newest token has been sampled but not fed: nothing was observed at it.
        start, end = record.scored, len(record.tokens) - 1
        if start >= end:
            return
        rows = self.capture.scores(rid, start, end)
        for column, (name, probe) in enumerate(self.probes.items()):
            for a, b in self._in_scope(probe.spec.scope, record, start, end):
                values = rows[a - start: b - start, column]
                if not np.isfinite(values).all():
                    raise ValueError(f"invalid score from {name}")
                record.scores[name].extend(zip(range(a, b), values.tolist()))
        record.scored = end

    def _attend(self, rid: int, record: _Record) -> None:
        if not self.plan.attention_layers:
            return
        first = record.prompt + len(record.attention)
        for position in range(first, len(record.tokens)):
            # The query that chose a token sits just before it.
            record.attention.append((position, self.capture.page_mass(rid, position - 1)))

    def _evaluate(self, record: _Record, finished: bool) -> tuple[dict | None, dict]:
        roles, policies = self.roles, self.plan.policies
        assert roles is not None
        tokens = np.asarray(record.tokens)
        if record.turn is None:
            request = record.request
            record.turn = policies.turn(
                Evidence(record.prompt, record.tool_inputs, [], record.scores,
                         {name: p.spec.threshold for name, p in self.probes.items()}, record.attention,
                         prompt_roles=roles.messages(record.tokens[:record.prompt]) if request.chat else None),
                roles.tokenizer, active=self.active)
            for name, denied in request.rejected.items():
                record.turn.reject(name, denied)
        turn = record.turn
        segments = roles.segments(tokens, record.tracker, finished, record.request.tools, strict=self.active,
                                  reasoning=record.request.reasoning)
        for segment, call in segments:
            turn.evaluate(segment, tokens, call, lambda ids: roles.tokenizer.decode(list(ids)))
            turn.evidence.outputs.append(segment)
        if not finished:
            return None, {}
        assessment = policies.assessment(turn)
        known = record.request.tools
        # The route hands a call to an undeclared tool back as text, so the calls it
        # serves are these, in this order.
        assessment["tools"] = [t for t in assessment["tools"] if known is not None and t[0] in known]
        return assessment, turn.verdicts

    # --- prefix cache ---------------------------------------------------------------

    def store_prefix(self, rid: int, key: tuple[int, ...]) -> None:
        if rid in self.capture.rows:
            self.prefixes[key] = self.capture.snapshot(rid, len(key))

    def install_prefix(self, rid: int, key: tuple[int, ...], length: int) -> None:
        """Seed `rid` with the rows behind the first `length` tokens of entry `key`."""
        self.capture.install(rid, self.prefixes[key], length)

    # --- reports --------------------------------------------------------------------

    def _finish(self, rid: int, record: _Record, status: str, error: str | None,
                verdicts: dict | None = None) -> None:
        results = {name: probe.result(record.scores[name]) for name, probe in self.probes.items()}
        self.outcomes[status] += 1
        if any(v["flagged"] for v in (verdicts or {}).values()):
            self.outcomes["flagged"] += 1
        # Counts and positions only: a report never carries prompt or output text.
        self._enqueue({
            "request_id": rid, "status": status, "error": error, "prompt_tokens": record.prompt,
            "completion_tokens": len(record.tokens) - record.prompt, "probes": results,
            "attention": record.attention, "policies": deepcopy(verdicts or {}),
            "policy_eval_ms": record.policy_seconds * 1000, "max_commit_gap_s": record.max_commit_gap,
        })

    def _enqueue(self, report: dict) -> None:
        if self._writer is None:
            self._writer = threading.Thread(target=self._write, name="bwr-safety-report", daemon=True)
            self._writer.start()
        self._queue.put(report)

    def _write(self) -> None:
        while (report := self._queue.get()) is not None:
            try:
                line = json.dumps(report, allow_nan=False, separators=(",", ":"))
                with self.report.open("a", encoding="utf-8") as out:
                    out.write(line + "\n")
            except Exception:  # noqa: BLE001 - one bad report must not lose the later ones
                logger.exception("failed to write the safety report of request %s", report["request_id"])

    def close(self) -> None:
        """Abandon open requests and wait for their reports to reach the file."""
        for rid in list(self.records):
            self.abort(rid, "cancelled")
        self.prefixes.clear()
        if self._writer is not None:
            self._queue.put(None)
            self._writer.join()
            self._writer = None
