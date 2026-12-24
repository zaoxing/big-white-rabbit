"""`POST /v1/completions`: a raw prompt, no chat template, no tool parsing."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel

from .common import sse_response
from .generation import Admitted, events
from .reasons import FINISH_REASONS
from .safety import SafetyStopped
from .schemas import ChatCompletionRequest, StreamOptions, _rid, usage_payload


class CompletionRequest(BaseModel):
    prompt: str | list[str]
    model: str | None = None
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    stop: str | list[str] | None = None
    n: int | None = None
    echo: bool = False
    logprobs: int | None = None
    suffix: str | None = None


def register_completions_routes(
    app: FastAPI | APIRouter, *, admit: Callable[..., Awaitable[Admitted]],
    record: Callable[..., None], request_finished: Callable[[str], None],
) -> None:
    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, http_request: Request):
        prompt = req.prompt
        if isinstance(prompt, list):
            if len(prompt) != 1:
                raise HTTPException(status_code=400, detail="send one prompt per request")
            prompt = prompt[0]
        # Refused, not ignored: a client that asked for logprobs and got a 200 without
        # them would read the absence as data.
        for field, unsupported in (
            ("n", req.n not in (None, 1)), ("logprobs", req.logprobs is not None),
            ("suffix", bool(req.suffix)),
        ):
            if unsupported:
                raise HTTPException(status_code=400, detail=f"{field} is not supported")
        # The same sampling fields under the same validators and profile defaults.
        inner = ChatCompletionRequest(
            messages=[], **req.model_dump(include={
                "model", "max_tokens", "temperature", "top_p", "top_k", "seed", "stop"}))
        cap_error = inner.cap_error()
        if cap_error is not None:
            raise HTTPException(status_code=400, detail=cap_error)
        completion_id = _rid("cmpl")
        adm = await admit(inner, http_request, completion_id, raw_prompt=prompt)
        source = events(adm, http_request, record=record,
                        on_finished=lambda: request_finished(adm.served))
        created = int(time.time())

        def body(text: str, reason: str | None) -> dict[str, Any]:
            return {
                "id": completion_id, "object": "text_completion", "created": created,
                "model": adm.served,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": reason}],
            }

        if req.stream:
            counted = req.stream_options is not None and req.stream_options.include_usage
            pending = {"usage": None} if counted else {}

            async def frames() -> AsyncIterator[bytes]:
                try:
                    if req.echo:
                        yield _data(body(prompt, None) | pending)
                    async for event in source:
                        reason = FINISH_REASONS.get(event.done, "stop") if event.done else None
                        yield _data(body(event.text, reason) | pending)
                        if event.done and counted:
                            yield _data(body("", None) | {
                                "choices": [], "usage": usage_payload(adm.n_prompt, event.n_completion)})
                except SafetyStopped as exc:
                    yield _data({"error": exc.body})
                yield b"data: [DONE]\n\n"

            return sse_response(frames())

        parts = [prompt] if req.echo else []
        reason, n_completion = "stop", 0
        async for event in source:
            parts.append(event.text)
            if event.done:
                reason, n_completion = FINISH_REASONS.get(event.done, "stop"), event.n_completion
        return {
            **body("".join(parts), reason),
            "usage": usage_payload(adm.n_prompt, n_completion),
        }


def _data(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
