# Adapted from BigRabbit (python/bigrabbit/server/responses_api.py, Apache-2.0); see
# NOTICE.
"""`POST /v1/responses`: the OpenAI Responses protocol, which Codex speaks.

Stateless, like the rest of this server: a client resends its whole context, and the
stateful fields are refused rather than half-honoured. Requests become the same
`ChatCompletionRequest` every other route admits, so the prompt cannot depend on which
protocol asked. Events are plain dicts; BigRabbit builds them from the `openai` package's
models, which this server does not depend on.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, ValidationError

from .common import sse_response, text_from_blocks
from .generation import Admitted, Event, events
from .safety import SafetyStopped
from .schemas import ChatCompletionRequest


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str | None = None
    input: str | list[dict[str, Any]]
    instructions: str | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stream: bool = False
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any | None = None
    reasoning: dict[str, Any] | None = None
    chat_template_kwargs: dict[str, Any] | None = None
    previous_response_id: str | None = None
    background: bool = False


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # `input_text` / `output_text` are this protocol's spellings of a text part.
        return text_from_blocks([
            {**p, "type": "text"} if isinstance(p, dict) and p.get("type") in ("input_text", "output_text")
            else p for p in content
        ])
    return json.dumps(content, ensure_ascii=False)


def _messages(req: ResponsesRequest) -> list[dict[str, Any]]:
    """Input items as chat messages, one per turn.

    Codex sends one assistant turn as several items (reasoning, a message, each call);
    left separate they would render as several assistant turns. System text is folded
    into one leading message, since the Qwen templates reject a second.
    """
    system = [req.instructions] if req.instructions else []
    messages: list[dict[str, Any]] = []

    def assistant() -> dict[str, Any]:
        if not messages or messages[-1]["role"] != "assistant":
            messages.append({"role": "assistant", "content": None, "tool_calls": []})
        return messages[-1]

    items = [{"role": "user", "content": req.input}] if isinstance(req.input, str) else req.input
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            role, text = item.get("role", "user"), _text(item.get("content"))
            if role in ("system", "developer"):
                system.append(text)
            elif role == "assistant":
                turn = assistant()
                if turn["content"] is not None or turn["tool_calls"]:
                    messages.append({"role": "assistant", "content": text, "tool_calls": []})
                else:
                    turn["content"] = text
            else:
                messages.append({"role": "user", "content": text})
        elif kind == "function_call":
            assistant()["tool_calls"].append({
                "id": item.get("call_id") or item.get("id"), "type": "function",
                "function": {"name": item.get("name", ""), "arguments": item.get("arguments") or "{}"},
            })
        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item.get("call_id"),
                             "content": _text(item.get("output"))})
        # Reasoning items are dropped: the templates strip past traces themselves.
        # Unknown kinds (web search and the like) name tools this server never offered.
    for m in messages:
        if m["role"] == "assistant" and not m["tool_calls"]:
            del m["tool_calls"]
    text = "\n\n".join(s for s in system if s)
    return ([{"role": "system", "content": text}] if text else []) + messages


def _tools(req: ResponsesRequest) -> list[dict[str, Any]] | None:
    out = []
    for tool in req.tools or ():
        if tool.get("type", "function") != "function":
            continue  # hosted tools run at OpenAI; there is nothing here to run them
        fn = tool["function"] if isinstance(tool.get("function"), dict) else tool
        shape = {"name": fn.get("name"), "parameters": fn.get("parameters") or {"type": "object"}}
        if fn.get("description"):
            shape["description"] = fn["description"]
        out.append({"type": "function", "function": shape})
    return out or None


def to_chat_request(req: ResponsesRequest) -> ChatCompletionRequest:
    choice = req.tool_choice
    if isinstance(choice, dict):
        choice = ({"type": "function", "function": {"name": choice.get("name")}}
                  if choice.get("type") == "function" else "auto")
    try:
        return ChatCompletionRequest(
            model=req.model, messages=_messages(req), tools=_tools(req), tool_choice=choice,
            stream=req.stream, temperature=req.temperature, top_p=req.top_p, top_k=req.top_k,
            max_completion_tokens=req.max_output_tokens,
            reasoning_effort=(req.reasoning or {}).get("effort"),
            chat_template_kwargs=req.chat_template_kwargs,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=exc.errors(include_url=False, include_context=False)) from exc


class _Output:
    """Builds the output items, emitting the event sequence that describes them."""

    def __init__(self, response_id: str, model: str, n_prompt: int) -> None:
        self.base = {"id": response_id, "object": "response", "created_at": int(time.time()), "model": model}
        self.n_prompt = n_prompt
        self.items: list[dict[str, Any]] = []
        self._open: dict[str, Any] | None = None
        self._seq = -1

    def event(self, kind: str, **fields: Any) -> dict[str, Any]:
        self._seq += 1
        return {"type": kind, "sequence_number": self._seq, **fields}

    def snapshot(self, status: str, n_completion: int | None = None, **extra: Any) -> dict[str, Any]:
        usage = None
        if n_completion is not None:
            usage = {
                "input_tokens": self.n_prompt, "output_tokens": n_completion,
                "total_tokens": self.n_prompt + n_completion,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            }
        return {**self.base, "status": status, "output": list(self.items), "usage": usage, "error": None,
                "incomplete_details": None, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                **extra}

    def _part(self) -> dict[str, Any]:
        assert self._open is not None
        if self._open["type"] == "reasoning":
            return {"type": "reasoning_text", "text": self._open["content"][0]["text"]}
        return {"type": "output_text", "text": self._open["content"][0]["text"], "annotations": []}

    def text(self, kind: str, delta: str) -> list[dict[str, Any]]:
        """Append to the open `message` or `reasoning` item, opening one if needed."""
        out = []
        index = len(self.items)
        if self._open is None or self._open["type"] != kind:
            out += self.close()
            index = len(self.items)
            item: dict[str, Any] = {"type": kind, "id": _id("rs" if kind == "reasoning" else "msg"),
                                    "status": "in_progress"}
            item.update({"summary": []} if kind == "reasoning" else {"role": "assistant"})
            out.append(self.event("response.output_item.added", output_index=index, item={**item, "content": []}))
            self._open = {**item, "content": [{"text": ""}]}
            if kind == "message":
                out.append(self.event("response.content_part.added", item_id=item["id"], output_index=index,
                                      content_index=0, part=self._part()))
        assert self._open is not None
        self._open["content"][0]["text"] += delta
        name = "reasoning_text" if kind == "reasoning" else "output_text"
        fields = {} if kind == "reasoning" else {"logprobs": []}
        out.append(self.event(f"response.{name}.delta", item_id=self._open["id"], output_index=index,
                              content_index=0, delta=delta, **fields))
        return out

    def close(self, status: str = "completed") -> list[dict[str, Any]]:
        if self._open is None:
            return []
        part, index = self._part(), len(self.items)
        item = {**self._open, "status": status, "content": [part]}
        where = {"item_id": item["id"], "output_index": index, "content_index": 0}
        if item["type"] == "reasoning":
            out = [self.event("response.reasoning_text.done", **where, text=part["text"])]
        else:
            out = [self.event("response.output_text.done", **where, text=part["text"], logprobs=[]),
                   self.event("response.content_part.done", **where, part=part)]
        out.append(self.event("response.output_item.done", output_index=index, item=item))
        self.items.append(item)
        self._open = None
        return out

    def call(self, event: Event) -> list[dict[str, Any]]:
        """A whole function call. Its arguments are known to be JSON only once complete."""
        assert event.call is not None
        out = self.close()
        index = len(self.items)
        item = {"type": "function_call", "id": _id("fc"), "call_id": event.call.id, "name": event.call.name,
                "arguments": event.call.arguments, "status": "completed"}
        where = {"item_id": item["id"], "output_index": index}
        out += [
            self.event("response.output_item.added", output_index=index,
                       item={**item, "arguments": "", "status": "in_progress"}),
            self.event("response.function_call_arguments.delta", **where, delta=event.call.arguments),
            self.event("response.function_call_arguments.done", **where, name=event.call.name,
                       arguments=event.call.arguments),
            self.event("response.output_item.done", output_index=index, item=item),
        ]
        self.items.append(item)
        return out

    def feed(self, event: Event) -> list[dict[str, Any]]:
        if event.reasoning:
            return self.text("reasoning", event.reasoning)
        if event.text:
            return self.text("message", event.text)
        if event.call is not None:
            return self.call(event)
        if event.done is None:
            return []
        truncated = event.done in ("length", "context")
        status = "incomplete" if truncated else "completed"
        out = self.close(status)
        extra = {"incomplete_details": {"reason": "max_output_tokens"}} if truncated else {}
        out.append(self.event(f"response.{status}", response=self.snapshot(status, event.n_completion, **extra)))
        return out

    def failed(self, code: str, message: str) -> list[dict[str, Any]]:
        return [*self.close("incomplete"), self.event(
            "response.failed", response=self.snapshot("failed", error={"code": code, "message": message}))]


def register_responses_routes(
    app: FastAPI | APIRouter, *, admit: Callable[..., Awaitable[Admitted]],
    record: Callable[..., None], request_finished: Callable[[str], None],
) -> None:
    @app.post("/v1/responses")
    async def responses(req: ResponsesRequest, http_request: Request):
        if req.background:
            raise HTTPException(status_code=400, detail="background mode is not supported")
        if req.previous_response_id:
            raise HTTPException(status_code=400, detail="previous_response_id is not supported (stateless "
                                                        "server); resend the full context in 'input'")
        if req.max_output_tokens is not None and req.max_output_tokens < 1:
            raise HTTPException(status_code=400, detail="max_output_tokens must be >= 1")
        response_id = _id("resp")
        adm = await admit(to_chat_request(req), http_request, response_id)
        source = events(adm, http_request, record=record,
                        on_finished=lambda: request_finished(adm.served))
        output = _Output(response_id, adm.served, adm.n_prompt)

        if not req.stream:
            last: list[dict[str, Any]] = []
            async for event in source:
                last = output.feed(event) or last
            return last[-1]["response"] if last and "response" in last[-1] else output.snapshot("incomplete")

        async def frames() -> AsyncIterator[bytes]:
            yield _frame(output.event("response.created", response=output.snapshot("in_progress")))
            yield _frame(output.event("response.in_progress", response=output.snapshot("in_progress")))
            try:
                async for event in source:
                    for item in output.feed(event):
                        yield _frame(item)
            except SafetyStopped as exc:
                for item in output.failed(exc.code, str(exc)):
                    yield _frame(item)
            except Exception as exc:  # noqa: BLE001 - Codex retries forever on a stream with no terminal event
                for item in output.failed("server_error", str(exc)):
                    yield _frame(item)

        return sse_response(frames())


def _frame(event: dict[str, Any]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n".encode()
