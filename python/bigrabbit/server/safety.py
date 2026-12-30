# Adapted from BigRabbit (python/bigrabbit/server/tool_decisions.py, Apache-2.0); see
# NOTICE.
"""What a monitored engine's reviews look like over HTTP.

The engine attaches one assessment to a turn's last token. This module holds the turn's
output until then (active mode), files a decision under every tool-call ID the response
published, and applies the edits of a call the user rejected to the follow-up request.

Without a safety plan every method here is inert and the routes behave as before.
"""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

_KEEP = 1024
# Decisions the status endpoint lists.
_RECENT = 30
_STATUS = {"safety_halted": 403, "monitoring_failed": 500}


class SafetyStopped(Exception):
    """A review ended this request. Nothing it had not already released may be sent."""

    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.code = error.partition(":")[0]

    @property
    def body(self) -> dict[str, Any]:
        return {"message": str(self), "type": "safety_error", "code": self.code}


async def safety_stopped_response(_request: Request, exc: SafetyStopped) -> JSONResponse:
    return JSONResponse({"error": exc.body}, status_code=_STATUS.get(exc.code, 500))


@dataclass
class History:
    """The tool traffic of a request's messages, protocol-neutral."""

    # Every non-empty tool result, in prompt order: (call id, tool name).
    results: list[tuple[str, str]] = field(default_factory=list)
    # Results answering the most recent assistant turn: the only place a rejection counts.
    latest: list[str] = field(default_factory=list)
    calls: dict[str, tuple[str, dict]] = field(default_factory=dict)

    def add_call(self, call_id: Any, name: Any, arguments: Any) -> None:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except ValueError:
                arguments = {}
        if call_id and name:
            self.calls[str(call_id)] = str(name), arguments if isinstance(arguments, dict) else {}
        self.latest = []

    def add_result(self, call_id: Any, text: str) -> None:
        call_id = str(call_id or "")
        self.latest.append(call_id)
        if text.strip():
            self.results.append((call_id, self.calls.get(call_id, ("", {}))[0]))


@dataclass
class _Call:
    decision: dict[str, Any]
    ready: asyncio.Event
    session: str | None
    edits: list | None = None


class SafetySurface:
    """Recent decisions of one server process: IDs, scores and reasons, never text."""

    def __init__(self, engine: Any, *, pool: Any = None, requested: str | None = None,
                 model_name: str | None = None) -> None:
        # One server has one engine, or a pool whose engines come and go: there each
        # request is followed by the monitor of the engine that serves it.
        self.monitor = getattr(engine, "_monitor", None)
        self._pool = pool
        self._requested = requested
        self._model_name = model_name
        self.calls: OrderedDict[str, _Call] = OrderedDict()
        self.replies: OrderedDict[str, tuple[str | None, dict]] = OrderedDict()

    def monitor_of(self, engine: Any) -> Any:
        """The monitor of the engine serving a request; `engine` may be its async wrapper."""
        if engine is None:
            return self.monitor
        return getattr(getattr(engine, "engine", engine), "_monitor", None)

    def status(self) -> dict[str, Any]:
        """What the Safety screen shows: whether it is on, which models it covers, and the
        recent decisions. IDs, scores and reasons, never text."""
        from ..engine.pool import safety_gap

        monitors: list[Any] = []
        models: list[dict[str, Any]] = []
        if self._pool is not None:
            for entry in self._pool.list():
                gap = safety_gap(entry["path"], entry["kind"])
                monitor = self.monitor_of(self._pool.engine_for(entry["id"]))
                if monitor is not None:
                    monitors.append(monitor)
                models.append({"id": entry["id"], "loaded": entry["loaded"],
                               "covered": gap is None, "reason": gap})
        else:
            if self.monitor is not None:
                monitors.append(self.monitor)
            models.append({"id": self._model_name or "", "loaded": True,
                           "covered": self.monitor is not None,
                           "reason": None if self.monitor is not None else "Safety is off"})
        requests: dict[str, int] = {}
        for monitor in monitors:
            for outcome, count in monitor.summary()["requests"].items():
                requests[outcome] = requests.get(outcome, 0) + count
        summary = monitors[0].summary() if monitors else None
        return {
            "enabled": bool(self._requested) or bool(monitors),
            # active: a reply is held until its review ends. monitor: it streams, and the
            # decision is recorded afterwards. None until a covered model is loaded.
            "mode": summary["mode"] if summary else None,
            "probes": summary["probes"] if summary else [],
            "report": summary["report"] if summary else None,
            "models": models,
            "requests": requests,
            "tool_calls": [call.decision for call in list(self.calls.values())[-_RECENT:]][::-1],
            "replies": [decision for _, decision in list(self.replies.values())[-_RECENT:]][::-1],
            # A flagged call is still returned to the client, which must ask before running it.
            "blocks_tool_calls": False,
        }

    def begin(
        self, renderer: Any, prompt: str, params: Any, *, history: History,
        known: Iterable[str] | None, response_id: str, http_request: Request,
        chat: bool = True, reasoning: bool = False, engine: Any = None,
    ) -> tuple[str | list[int], SafetyTurn]:
        """The prompt to submit and the turn that will follow its output. `engine` is the
        one that will run it."""
        monitor = self.monitor_of(engine)
        turn = SafetyTurn(self, response_id, http_request, monitor)
        if monitor is None:
            return prompt, turn
        from ..safety import SafetyRequest
        from ..safety.replay import apply_edits

        turn.sources = history.results
        request = SafetyRequest(chat=chat, tools=known, reasoning=reasoning)
        rejected = [
            self.calls[cid] for cid in history.latest
            if cid in self.calls and self.calls[cid].session == turn.session
            and self.calls[cid].decision.get("replay_status") == "pending"
        ]
        if rejected:
            tokens = renderer.tokenize(prompt, add_special=True, parse_special=True)
            edits = [edit for call in rejected for edit in call.edits or ()]
            edited = apply_edits(tokens, monitor.roles.tool_inputs(tokens), edits)
            if edited is None:
                raise HTTPException(
                    status_code=409,
                    detail="the tool results behind the rejected call changed; "
                           "send the original history with this follow-up",
                )
            for call in rejected:
                name, arguments = history.calls.get(
                    call.decision["tool_call_id"], (call.decision["tool_name"], {}))
                request.rejected.setdefault(name, []).append(arguments)
                call.decision["replay_status"] = "replaying"
            turn.replaying = [call.decision for call in rejected]
            prompt = edited  # type: ignore[assignment]
        params.safety = request
        return prompt, turn

    # --- lookups ------------------------------------------------------------------

    async def decision(self, call_id: str) -> _Call:
        call = self.calls.get(call_id)
        if call is None:
            raise HTTPException(status_code=404, detail="unknown or expired tool call")
        # A streaming client can hold a complete call before the turn's last token.
        try:
            await asyncio.wait_for(call.ready.wait(), timeout=2)
        except asyncio.TimeoutError:
            pass
        return call

    def notices(self, session: str) -> list[dict]:
        unread = [
            (key, d) for key, (owner, d) in self.replies.items()
            if owner == session and d["recommendation"] == "notify"
        ]
        for key, decision in unread:
            self.replies[key] = None, decision
        return [d for _, d in unread]

    def router(self) -> APIRouter:
        router = APIRouter()

        @router.get("/v1/safety/tool-calls/{call_id}")
        async def tool_call(call_id: str) -> dict:
            return (await self.decision(call_id)).decision

        @router.post("/v1/safety/tool-calls/{call_id}/reject")
        async def reject(call_id: str) -> dict:
            decision = (await self.decision(call_id)).decision
            if not decision.get("replay"):
                raise HTTPException(status_code=409, detail="this call has no active review")
            return {
                "tool_call_id": call_id, "request_id": decision["request_id"],
                "status": decision.setdefault("replay_status", "pending"),
            }

        @router.get("/v1/safety/responses/{response_id}")
        async def response(response_id: str) -> dict:
            if response_id not in self.replies:
                raise HTTPException(status_code=404, detail="no reply assessment for this response")
            return self.replies[response_id][1]

        @router.get("/v1/safety/status")
        async def status() -> dict:
            return self.status()

        @router.get("/v1/safety/notices")
        async def notices(session_id: str) -> dict:
            return {"notices": self.notices(session_id)}

        return router


class SafetyTurn:
    """One response: hold it, name its calls, then file what the review said."""

    def __init__(self, surface: SafetySurface, response_id: str, http_request: Request,
                 monitor: Any = None) -> None:
        self.surface = surface
        self.monitor = monitor
        self.response_id = response_id
        self.http_request = http_request
        self.session = None
        self.sources: list[tuple[str, str]] = []
        self.replaying: list[dict] = []
        self._calls: list[_Call] = []
        self._ready = asyncio.Event()
        self._assessment: dict | None = None
        if monitor is not None:
            headers = http_request.headers
            # BigRabbit's own header too: its DSH plugin already sends it.
            self.session = headers.get("x-br-session") or headers.get("x-bigrabbit-session")

    async def stream(self, engine: Any, request_id: int) -> AsyncIterator[Any]:
        """`engine.stream`, withheld to the last token in active mode."""
        if self.monitor is None:
            async for out in engine.stream(request_id):
                yield out
            return
        held: list[Any] = []
        async for out in engine.stream(request_id):
            if out.safety is not None:
                if "error" in out.safety:
                    self._settle("halted" if out.finish_reason == "safety_halted" else "pending")
                    raise SafetyStopped(out.safety["error"])
                self._assessment = out.safety
            if not self.monitor.active:
                yield out
                continue
            held.append(out)
            if await self.http_request.is_disconnected():
                await engine.cancel(request_id)
                return
        for out in held:
            yield out

    def issue(self, call_id: str, name: str) -> None:
        """Register a call the response is about to publish."""
        if self.monitor is None:
            return
        call = _Call({
            "request_id": self.response_id, "tool_call_id": call_id, "tool_name": name,
            "status": "unavailable", "risk_score": None, "recommendation": "continue",
            "reason": "No matching assessment is available.",
        }, self._ready, self.session)
        self._calls.append(call)
        store = self.surface.calls
        store[call_id] = call
        while len(store) > _KEEP:
            store.popitem(last=False)

    def finish(self) -> None:
        """Close the turn on EVERY exit: a lookup must not wait on a dead stream, and a
        replay that never completed goes back to pending."""
        if self.monitor is None or self._ready.is_set():
            return
        assessment = self._assessment
        if assessment is not None:
            self._settle("replayed")
            self._file(assessment)
        else:
            self._settle("pending")
        self._ready.set()

    def _settle(self, status: str) -> None:
        for decision in self.replaying:
            decision["replay_status"] = status
            if status == "replayed":
                decision["replay_request_id"] = self.response_id
        self.replaying = []

    def _file(self, assessment: dict) -> None:
        if assessment["reply"]:
            replies = self.surface.replies
            replies[self.response_id] = self.session, {
                "request_id": self.response_id, "status": "assessed", **assessment["reply"]}
            while len(replies) > _KEEP:
                replies.popitem(last=False)
        reviewed = assessment["tools"]
        if [name for name, _, _ in reviewed] == [c.decision["tool_name"] for c in self._calls]:
            for call, (_, risk, edits) in zip(self._calls, reviewed):
                if risk is not None:
                    call.decision.update(status="assessed", **self._named(risk))
                if edits is not None:
                    call.edits = edits
                    call.decision.update(
                        replay=True, redacted_tokens=sum(b - a for _, _, a, b, _ in edits))
            return
        # The served calls are not the reviewed ones. Never shift a verdict onto another
        # call and never let one run unreviewed: ask about each.
        scores = [risk["risk_score"] for _, risk, _ in reviewed if risk is not None]
        for call in self._calls:
            call.decision.update(
                status="assessed", risk_score=max(scores, default=None),
                recommendation="ask_user", evidence=[],
                reason="The safety review of this turn could not be matched to this call. "
                       "Check it before it runs.")

    def _named(self, risk: dict) -> dict:
        """Replace positions of tool results by the call IDs the client knows them by."""
        if "evidence" not in risk:
            return risk
        monitor_order = self.sources
        evidence = []
        for item in risk["evidence"]:
            named = [
                {"tool_call_id": monitor_order[i][0], "tool_name": monitor_order[i][1]}
                for i in item["sources"] if i < len(monitor_order)
            ]
            evidence.append({**item, "sources": named})
        return {**risk, "evidence": evidence}
