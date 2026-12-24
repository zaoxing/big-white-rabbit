"""One admitted request and its output as protocol-neutral events.

`/v1/responses` and `/v1/completions` are written against this instead of repeating the
loop `/v1/chat/completions` and `/v1/messages` each carry: stop filter, then reasoning
split, then tool parser, in that order, with the slot, the counters, the review and the
pool bracket all closed in one finally.
"""

from __future__ import annotations

import sys
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from fastapi import Request

from ..engine.config import RequestParams, StopSequenceFilter
from .common import counts_as_token
from .reasoning import ReasoningSplitter
from .safety import SafetyTurn
from .tools import ParsedToolCall, ToolCallStreamParser


@dataclass
class Admitted:
    engine: Any
    request_id: int
    served: str
    prompt: str                   # as rendered, before any replay edit
    params: RequestParams
    known_tools: set[str] | None
    thinking: bool
    n_prompt: int
    cached_before: int
    t_submit: float
    turn: SafetyTurn


@dataclass
class Event:
    """Exactly one of the first three is set, except on the last event of a turn."""

    text: str = ""
    reasoning: str = ""
    call: ParsedToolCall | None = None
    # Last event only: the engine's own reason, and what the turn cost.
    done: str | None = None
    n_completion: int = 0


def outcome_of(completed: bool) -> str:
    """How a request ended, read from inside a `finally`."""
    if completed:
        return "successful"
    error = sys.exc_info()[1]
    if error is None or not isinstance(error, Exception):
        return "cancelled"  # client gone: a plain return, GeneratorExit, CancelledError
    return "failed"


async def events(
    adm: Admitted, http_request: Request, *,
    record: Callable[..., None], on_finished: Callable[[], None],
) -> AsyncIterator[Event]:
    """The turn's output in order. Ends without a `done` event if the client hung up."""
    stopper = StopSequenceFilter(adm.params.stop)
    splitter = ReasoningSplitter(adm.thinking, adm.prompt)
    parser = ToolCallStreamParser(adm.known_tools)
    n_completion = 0
    t_first: float | None = None
    completed = False

    def through(piece: str, *, final: bool) -> list[Event]:
        reasoning, text = splitter.push(piece)
        if final:
            more, tail = splitter.flush()
            reasoning, text = reasoning + more, text + tail
        content, calls = parser.push(text)
        if final:
            content += parser.flush()[0]
        out = [Event(reasoning=reasoning)] if reasoning else []
        if content:
            out.append(Event(text=content))
        for call in calls:
            adm.turn.issue(call.id, call.name)
            out.append(Event(call=call))
        return out

    try:
        async for out in adm.turn.stream(adm.engine, adm.request_id):
            if t_first is None:
                t_first = time.perf_counter()
            if await http_request.is_disconnected():
                await adm.engine.cancel(adm.request_id)
                return
            if counts_as_token(out):
                n_completion += 1
            piece, hit = stopper.push(out.piece)
            final = hit or out.finished
            if final and not hit:
                piece += stopper.flush()
            for event in through(piece, final=final):
                yield event
            if final:
                completed = True
                adm.turn.finish()
                reason = "stop_sequence" if hit else (out.finish_reason or "eog")
                yield Event(done=reason, n_completion=n_completion)
                return
    finally:
        adm.engine.release(adm.request_id)
        adm.turn.finish()
        record(
            adm.engine, n_prompt=adm.n_prompt, n_completion=n_completion,
            cached_before=adm.cached_before, t_submit=adm.t_submit, t_first=t_first,
            model=adm.served, outcome=outcome_of(completed),
        )
        on_finished()
