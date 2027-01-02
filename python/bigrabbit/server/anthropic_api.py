"""The Anthropic Messages API surface: POST /v1/messages.

Shares everything below the protocol with the OpenAI surface -- the same engine, the same
prompt injection, and the same tool-call parser. The translation happens at the edges:

  * Anthropic tool declarations (`{name, description, input_schema}`) are converted to
    the OpenAI shape before rendering, so the `<tools>` block the model sees is
    byte-identical whichever API the client used. The model's chat template was trained
    on the OpenAI-shaped object, so the wire format of the REQUEST must not leak into
    the prompt.
  * Tool calls come back out of the shared parser with `arguments` as a JSON string
    (OpenAI's spelling) and are inflated to an `input` object here (Anthropic's).

That is what keeps the two surfaces from drifting: one prompt format, one parser, two
serialisations.
"""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from .._br_metal import Model
from ..engine.async_engine import AsyncEngine
from ..engine.config import RequestParams, StopSequenceFilter, normalize_stops
from ..engine.mlx_engine import MLXEngine
from ..engine.pool import ModelPoolError
from . import anthropic_schemas as A
from .common import (
    block_text,
    count_tokens,
    counts_as_token,
    sse_response,
    submit_request,
    text_from_blocks,
)
from .generation import outcome_of
from .params import build_params
from .reasoning import ReasoningSplitter, split_reasoning

# Single source -- see server/reasons.py. Re-exported so
# `from server.anthropic_api import _STOP_REASONS` keeps working.
from .reasons import STOP_REASONS as _STOP_REASONS  # noqa: F401
from .safety import History, SafetyStopped, SafetySurface, SafetyTurn
from .schemas import ChatCompletionRequest, max_tokens_error
from .tools import (
    ParsedToolCall,
    ToolCallStreamParser,
    inject_tools,
    native_message,
    parse_tool_calls,
    render_assistant_turn,
    render_native,
    render_tool_response,
    resolve_tool_choice,
    tool_names,
)


class CountTokensRequest(A.MessagesRequest):
    """A Messages request that generates nothing, so it has no cap to require."""

    max_tokens: int = 1


def _system_text(system: str | list[dict[str, Any]] | None) -> str:
    """Flatten the top-level `system` field, which may be a string or a block list."""
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    # Delegates to the shared helper so the predicate cannot drift (see server/common.py).
    return text_from_blocks(system)


def _system_prompt(req: A.MessagesRequest) -> str:
    """The `system` field and any system turns in `messages`, as one leading text: the
    Qwen3.5+ templates raise on a system message anywhere else."""
    parts = [_system_text(req.system)]
    parts += [_system_text(m.content) for m in req.messages if m.role == "system"]
    return "\n\n".join(p for p in parts if p)


def _tool_result_text(block: dict[str, Any]) -> str:
    """The text of a tool_result block, whose content may itself be blocks."""
    content = block.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return text_from_blocks(content)
    if content is None:
        return ""
    # A client may put a bare object there; serialise rather than drop the result.
    return json.dumps(content, ensure_ascii=False)


def _message_pairs(req: A.MessagesRequest) -> list[tuple[str, str]]:
    """Anthropic messages -> `(role, text)` pairs for the chat templater.

    Two shapes need real translation rather than flattening:
      * an ASSISTANT turn's `tool_use` blocks must be re-rendered as `<tool_call>` syntax,
        or the assistant's side of a tool exchange vanishes from the prompt;
      * a USER turn's `tool_result` blocks become `<tool_response>` wrapped text, and a
        run of them collapses into ONE user turn, as the template does.
    """
    pairs: list[tuple[str, str]] = []
    system = _system_prompt(req)
    if system:
        pairs.append(("system", system))

    for msg in req.messages:
        if msg.role == "system":
            continue
        if isinstance(msg.content, str):
            pairs.append((msg.role, msg.content))
            continue

        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[str] = []
        for block in msg.content:
            # Text blocks delegate to the shared predicate so the
            # ``type in (None, "text")`` check lives in one place.
            t = block_text(block) if isinstance(block, dict) else None
            if t is not None:
                texts.append(t)
                continue
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_use":
                name = block.get("name")
                if isinstance(name, str) and name:
                    # Hand the shared renderer the OpenAI shape it expects; it accepts an
                    # object for `arguments` and serialises it itself.
                    tool_calls.append(
                        {
                            "function": {
                                "name": name,
                                "arguments": block.get("input") or {},
                            }
                        }
                    )
            elif btype == "tool_result":
                tool_results.append(render_tool_response(_tool_result_text(block)))

        body = "".join(texts)
        if msg.role == "assistant":
            rendered = render_assistant_turn(body, tool_calls)
            if rendered:
                pairs.append(("assistant", rendered))
        else:
            # Results first: they answer the previous assistant turn, and the template
            # emits them as their own user turn.
            if tool_results:
                merged = "\n".join(tool_results)
                if body:
                    merged = f"{merged}\n{body}"
                pairs.append(("user", merged))
            elif body:
                pairs.append(("user", body))
    return pairs


def _native_messages(req: A.MessagesRequest) -> list[dict[str, Any]]:
    """`_message_pairs` for a model that renders tools itself: the same turns, with
    calls and results still structured."""
    system = _system_prompt(req)
    out = [native_message("system", system)] if system else []
    for msg in req.messages:
        if msg.role == "system":
            continue
        blocks = [{"type": "text", "text": msg.content}] if isinstance(msg.content, str) else msg.content
        calls = [
            {"id": b.get("id"), "function": {"name": b.get("name"), "arguments": b.get("input") or {}}}
            for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
        out += [
            native_message("tool", _tool_result_text(b), tool_call_id=b.get("tool_use_id"))
            for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"
        ]
        text = text_from_blocks(blocks)
        if text or calls:
            out.append(native_message(msg.role, text, calls))
    return out


def _tool_history(req: A.MessagesRequest) -> History:
    history = History()
    for msg in req.messages:
        if msg.role == "assistant":
            history.latest = []
        for block in msg.content if isinstance(msg.content, list) else ():
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                history.add_call(block.get("id"), block.get("name"), block.get("input"))
            elif block.get("type") == "tool_result":
                history.add_result(block.get("tool_use_id"), _tool_result_text(block))
    return history


def _openai_tool_choice(choice: Any) -> Any:
    """Anthropic's tool_choice -> the OpenAI spelling.

    Translating rather than branching keeps ONE injection path: `inject_tools` derives
    the mode itself via `tools.resolve_tool_choice`, so re-deriving it here would be a
    second copy of that logic waiting to disagree with the first.

    Anthropic says `any` for "call something" and `tool` + `name` for "call this one",
    where OpenAI says `required` and a named function. Unknown spellings fall through to
    `auto`, matching the OpenAI surface's permissiveness.
    """
    if choice is None:
        return None
    holder = choice if isinstance(choice, dict) else choice.model_dump(exclude_none=True)
    ctype = str(holder.get("type") or "auto").lower()
    if ctype == "none":
        return "none"
    if ctype == "any":
        return "required"
    if ctype == "tool":
        name = holder.get("name")
        if isinstance(name, str) and name:
            return {"type": "function", "function": {"name": name}}
        return "required"
    return "auto"


def _openai_tools(req: A.MessagesRequest) -> list[dict[str, Any]]:
    return [t.to_openai_shape() for t in (req.tools or [])]


def _parsing_names(
    oai_tools: list[dict[str, Any]], oai_choice: Any
) -> set[str] | None:
    """Tool names to accept in the output, or None meaning "do not parse at all".

    The same rule as the OpenAI surface's `app._parsing_names`, on the translated
    request: no `tools` means this is not a tool turn, and `tool_choice: none` means the
    client will not dispatch calls -- either way `<tool_call>` text the model produced
    anyway (replaying a prior tool exchange primes it to) is just text, and turning it
    into a `tool_use` block would hand the client a call it never offered to make.

    Follow-up contract: history (`tool_use` / `tool_result` blocks) still renders into
    the prompt even when `tools` is omitted, so the model sees context; new output is
    NOT parsed unless tools are declared this turn.

    `None` is safe to pass straight to the parser: it is the parser's own spelling of
    "off". It used to also be its spelling of "accept ANY name", which is how this route
    ended up emitting tool_use blocks for a request with no tools at all.
    """
    if not oai_tools:
        return None
    mode, _forced = resolve_tool_choice(oai_choice)
    if mode == "none":
        return None
    return tool_names(oai_tools)


def _request_params(req: A.MessagesRequest) -> RequestParams:
    return build_params(
        max_tokens=req.max_tokens,
        stop=normalize_stops(req.stop_sequences),
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
    )


def _sampling_request(req: A.MessagesRequest) -> ChatCompletionRequest:
    """This request's sampling fields in the OpenAI spelling.

    The merge of an exposed profile's defaults with a request's explicit values
    lives in `app._request_params` ("a profile is a default, not an override").
    Rather than copy that rule here and let the two surfaces disagree about it,
    the Anthropic request is re-spelled as the sampling-only subset of the OpenAI
    one and handed to the same builder. `messages` is not part of sampling and is
    left empty; the builder never reads it.
    """
    return ChatCompletionRequest(
        messages=[],
        model=req.model,
        max_tokens=req.max_tokens,
        stop=req.stop_sequences,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
    )


def _input_object(call: ParsedToolCall) -> dict[str, Any]:
    """`arguments` (a JSON string, OpenAI's spelling) -> `input` (an object).

    A call whose arguments are not a JSON object still has to serialise: Anthropic's
    `input` is typed as an object, so an unparseable body is surfaced under a key rather
    than dropped or 500-ing.
    """
    try:
        parsed = json.loads(call.arguments)
    except (TypeError, ValueError):
        return {"_raw": call.arguments}
    return parsed if isinstance(parsed, dict) else {"_value": parsed}


def register_anthropic_routes(
    router: APIRouter,
    *,
    model: Model | MLXEngine,
    async_engine: AsyncEngine,
    model_name: str,
    resolve=None,
    render_prompt,
    request_started=None,
    request_finished=None,
    record: Callable[..., None] | None = None,
    prefix_tokens: Callable[[object], int] | None = None,
    request_params: Callable[..., RequestParams] | None = None,
    safety: SafetySurface | None = None,
) -> None:
    """Mount /v1/messages. `render_prompt(renderer, pairs)` is injected rather than
    reimplemented so the Anthropic surface cannot drift from the OpenAI one on prompt
    construction; it takes the renderer per call because in pool mode that is a
    per-request object, not a per-server one.

    `request_started` / `request_finished` are the pool's in-flight bracket (see
    app.build_app): the route calls them around every request so an eviction waits
    for this surface's live generations exactly as it does for the OpenAI one.

    `record` / `prefix_tokens` are the server's stats hooks, the same `_record` and
    `_prefix_tokens` the OpenAI route uses (app.build_app binds the ServerStats): a
    request on this surface is a request that happened, and /admin/api/stats
    reported zero of them until it was folded in from the same finally blocks.

    `request_params(req, defaults=overlay)` is the OpenAI route's builder, injected
    so an exposed profile's sampling bundle is merged by ONE rule on both surfaces;
    see `_sampling_request`. Without it the overlay `resolve` returns is ignored,
    which is what this route used to do.
    """

    def _cached_tokens(engine: object) -> int:
        return prefix_tokens(engine) if prefix_tokens is not None else 0

    def _record(engine: object, **counts: Any) -> None:
        if record is not None:
            record(engine, **counts)

    async def _resolved(requested: str | None):
        if resolve is None:
            return model_name, async_engine, model, {}
        try:
            return await resolve(requested)
        except ModelPoolError as exc:
            # A model id the pool does not know is the client's mistake, and
            # the OpenAI route already says so with this exact 400. Letting it
            # escape here turned the same typo into a 500 on this surface.
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _thinking(req: A.MessagesRequest, renderer: object) -> bool:
        return (
            (req.thinking or {}).get("type") == "enabled"
            and getattr(renderer, "supports_thinking", False)
        )

    def _render(req: A.MessagesRequest, renderer: Any) -> str:
        """The one prompt both routes below mean: what is counted is what is sent."""
        pairs = _message_pairs(req)
        if not pairs:
            raise HTTPException(status_code=400, detail="messages contained no content")
        if getattr(renderer, "native_chat", False):
            try:
                return render_native(
                    renderer, _native_messages(req), _openai_tools(req),
                    _openai_tool_choice(req.tool_choice), thinking=_thinking(req, renderer))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        # inject_tools is a no-op for "none" or an empty tool list, so this is the same
        # single path the OpenAI route takes.
        pairs = inject_tools(pairs, _openai_tools(req), _openai_tool_choice(req.tool_choice))
        if _thinking(req, renderer):
            return render_prompt(renderer, pairs, thinking=True)
        return render_prompt(renderer, pairs)

    @router.post("/v1/messages/count_tokens")
    async def count_message_tokens(req: CountTokensRequest) -> dict[str, int]:
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        served, _engine, renderer_r, _overlay = await _resolved(req.model)
        if request_started is not None:
            request_started(served)
        try:
            return {"input_tokens": count_tokens(renderer_r, _render(req, renderer_r))}
        finally:
            if request_finished is not None:
                request_finished(served)

    @router.post("/v1/messages")
    async def create_message(req: A.MessagesRequest, http_request: Request):
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must not be empty")
        # The same rule the OpenAI surface applies, from the same implementation: two
        # copies of "the cap must be positive" would be free to drift, which is exactly
        # how the two surfaces came to disagree about it (this route 400'd; the other
        # served a one-token 200). The status stays 400, as it has always been here.
        cap_error = max_tokens_error(("max_tokens", req.max_tokens))
        if cap_error is not None:
            raise HTTPException(status_code=400, detail=cap_error)

        if not _message_pairs(req):
            raise HTTPException(status_code=400, detail="messages contained no content")
        known = _parsing_names(_openai_tools(req), _openai_tool_choice(req.tool_choice))

        # Resolve BEFORE rendering: in pool mode the tokenizer belongs to
        # whichever model the request named, and there is no server-wide one
        # to fall back on. Rendering first, against the registration-time
        # renderer, 500'd every /v1/messages on a pool server. The OpenAI
        # route has always done it in this order.
        served, engine_r, renderer_r, overlay = await _resolved(req.model)

        def _finished(mid: str) -> None:
            if request_finished is not None:
                request_finished(mid)

        # Started straight after resolve, with no await in between, so an
        # eviction cannot land in the gap; closed on every exit below.
        if request_started is not None:
            request_started(served)
        streaming = False
        turn: SafetyTurn | None = None
        try:
            prompt = rendered = _render(req, renderer_r)
            thinking = _thinking(req, renderer_r)
            # The profile supplies DEFAULTS: an explicit value on the request
            # always wins, exactly as on /v1/chat/completions.
            if request_params is not None:
                params = request_params(_sampling_request(req), defaults=overlay)
            else:
                params = _request_params(req)
            n_prompt = count_tokens(renderer_r, prompt)
            # Read BEFORE submitting, as the OpenAI route does: the delta across
            # the request is how many prompt tokens the prefix cache served.
            cached_before = _cached_tokens(engine_r)
            message_id = A.new_message_id()
            if safety is not None:
                prompt, turn = safety.begin(
                    renderer_r, prompt, params, history=_tool_history(req),
                    known=known, response_id=message_id, http_request=http_request,
                    reasoning=thinking, engine=engine_r,
                )
            t_submit = time.perf_counter()
            request_id = await submit_request(engine_r, prompt, params)

            # Read back off the params the ENGINE was given, so the sequences the engine
            # stops on and the ones the wire truncates on cannot be two different lists.
            stops = params.stop
            if req.stream:
                streaming = True  # the generator's finally closes the bracket
                return sse_response(
                    _stream(
                        engine_r,
                        request_id,
                        served,
                        known,
                        n_prompt,
                        http_request,
                        stops,
                        on_finished=lambda: _finished(served),
                        record=_record,
                        cached_before=cached_before,
                        t_submit=t_submit,
                        turn=turn,
                        thinking=thinking,
                        prompt=rendered,
                    ),
                )

            # Same filter, same pieces, same order as the streaming path below: that is what
            # makes the assembled body equal the streamed text rather than resemble it.
            stopper = StopSequenceFilter(stops)
            completed = False
            try:
                parts: list[str] = []
                n_completion = 0
                reason = "eog"
                t_first: float | None = None
                source = (
                    engine_r.stream(request_id) if turn is None
                    else turn.stream(engine_r, request_id)
                )
                async for out in source:
                    if t_first is None:
                        t_first = time.perf_counter()
                    if await http_request.is_disconnected():
                        await engine_r.cancel(request_id)
                        break
                    if counts_as_token(out):
                        n_completion += 1
                    emittable, hit = stopper.push(out.piece)
                    parts.append(emittable)
                    if hit:
                        reason = "stop_sequence"
                        completed = True
                        break  # `release` cancels anything still in flight
                    if out.finished:
                        completed = True
                        reason = out.finish_reason or "eog"
                else:
                    parts.append(stopper.flush())
            finally:
                engine_r.release(request_id)
                _record(
                    engine_r,
                    n_prompt=n_prompt, n_completion=n_completion,
                    cached_before=cached_before,
                    t_submit=t_submit, t_first=t_first, model=served,
                    outcome=outcome_of(completed),
                )

            trace, raw = split_reasoning("".join(parts), thinking, rendered)
            try:
                parsed = parse_tool_calls(raw, known, id_factory=A.new_tool_use_id)
            except Exception:  # noqa: BLE001 - a parse failure must degrade, not 500
                parsed = None

            blocks: list[A.ThinkingBlock | A.TextBlock | A.ToolUseBlock] = []
            if trace:
                blocks.append(A.ThinkingBlock(thinking=trace))
            stop_reason = _STOP_REASONS.get(reason, "end_turn")
            if parsed is not None and parsed.tool_calls:
                if parsed.content:
                    blocks.append(A.TextBlock(text=parsed.content))
                for call in parsed.tool_calls:
                    if turn is not None:
                        turn.issue(call.id, call.name)
                    blocks.append(
                        A.ToolUseBlock(id=call.id, name=call.name, input=_input_object(call))
                    )
                stop_reason = "tool_use"
            else:
                text = parsed.content if parsed is not None else raw
                # Anthropic always returns at least one block; an empty generation is an
                # empty text block, not an empty list.
                blocks.append(A.TextBlock(text=text or ""))

            if turn is not None:
                turn.finish()
            return A.MessagesResponse(
                id=message_id,
                content=blocks,
                model=served,
                stop_reason=stop_reason,
                # Which sequence matched, the field Anthropic clients read to learn which
                # delimiter ended the turn. Only ever set together with the matching
                # stop_reason: a turn that ended as tool_use did not end at a delimiter.
                stop_sequence=stopper.matched if stop_reason == "stop_sequence" else None,
                usage=A.Usage(input_tokens=n_prompt, output_tokens=n_completion),
            )
        finally:
            if not streaming:
                _finished(served)
                if turn is not None:
                    turn.finish()


async def _stream(
    engine: AsyncEngine,
    request_id: int,
    model_name: str,
    known: set[str] | None,
    n_prompt: int,
    http_request: Request,
    stops: tuple[str, ...] = (),
    on_finished: Callable[[], None] | None = None,
    record: Callable[..., None] | None = None,
    cached_before: int = 0,
    t_submit: float = 0.0,
    turn: SafetyTurn | None = None,
    thinking: bool = False,
    prompt: str = "",
) -> AsyncIterator[bytes]:
    """Emit the Anthropic event sequence.

    Text is streamed incrementally through the shared parser (so `<tool_call>` syntax is
    withheld rather than leaking into a text block); `known=None` makes that parser a
    pass-through, because it means the client offered no tools -- or said it will not
    dispatch calls -- so there is nothing to withhold. Tool calls are emitted as their
    own blocks once complete: their arguments are only known to be well-formed after the
    closing tag, and streaming `input_json_delta` fragments before that would force a
    client to handle a call we might still reject.
    """
    message_id = turn.response_id if turn is not None else A.new_message_id()
    parser = ToolCallStreamParser(known, id_factory=A.new_tool_use_id)
    # Upstream of the tool parser, for the reason spelled out in app._sse: a stop
    # sequence is defined over the model's raw output (which is what the engine scans),
    # and filtering before parsing means the parser never holds a byte the client must
    # not receive.
    stopper = StopSequenceFilter(stops)

    splitter = ReasoningSplitter(thinking, prompt)

    index = 0
    text_open = False
    trace_open = False
    completed = False
    n_completion = 0
    stop_reason = "end_turn"
    t_first: float | None = None

    try:
        yield A.sse(
            "message_start",
            A.MessageStartEvent(
                message=A.MessageStartMessage(
                    id=message_id,
                    model=model_name,
                    usage=A.Usage(input_tokens=n_prompt, output_tokens=0),
                )
            ).model_dump(),
        )

        def open_text() -> bytes:
            return A.sse(
                "content_block_start",
                A.ContentBlockStartEvent(
                    index=index, content_block=A.TextBlock(text="")
                ).model_dump(),
            )

        def trace_frames(trace: str) -> list[bytes]:
            nonlocal trace_open
            frames = []
            if not trace_open:
                trace_open = True
                frames.append(A.sse("content_block_start", A.ContentBlockStartEvent(
                    index=index, content_block=A.ThinkingBlock(thinking="")).model_dump()))
            frames.append(A.sse("content_block_delta", A.ContentBlockDeltaEvent(
                index=index, delta=A.ThinkingDelta(thinking=trace)).model_dump()))
            return frames

        def close_trace() -> list[bytes]:
            nonlocal trace_open, index
            if not trace_open:
                return []
            trace_open = False
            index += 1
            return [A.sse("content_block_stop", A.ContentBlockStopEvent(index=index - 1).model_dump())]

        def emit_call(call: ParsedToolCall, idx: int) -> list[bytes]:
            """A whole tool_use block: start, one input_json_delta, stop."""
            if turn is not None:
                turn.issue(call.id, call.name)
            frames = [
                A.sse(
                    "content_block_start",
                    A.ContentBlockStartEvent(
                        index=idx,
                        content_block=A.ToolUseBlock(id=call.id, name=call.name, input={}),
                    ).model_dump(),
                ),
                A.sse(
                    "content_block_delta",
                    A.ContentBlockDeltaEvent(
                        index=idx,
                        delta=A.InputJsonDelta(
                            partial_json=json.dumps(
                                _input_object(call), ensure_ascii=False
                            )
                        ),
                    ).model_dump(),
                ),
                A.sse(
                    "content_block_stop",
                    A.ContentBlockStopEvent(index=idx).model_dump(),
                ),
            ]
            return frames

        source = engine.stream(request_id) if turn is None else turn.stream(engine, request_id)
        async for out in source:
            if t_first is None:
                t_first = time.perf_counter()
            if await http_request.is_disconnected():
                await engine.cancel(request_id)
                return

            if counts_as_token(out):
                n_completion += 1
            piece, hit = stopper.push(out.piece)
            trace, piece = splitter.push(piece)
            if trace:
                for frame in trace_frames(trace):
                    yield frame
            try:
                text, calls = parser.push(piece)
            except Exception:  # noqa: BLE001 - degrade to raw text
                text, calls = piece, []

            if text or calls:
                for frame in close_trace():
                    yield frame
            if text:
                if not text_open:
                    yield open_text()
                    text_open = True
                yield A.sse(
                    "content_block_delta",
                    A.ContentBlockDeltaEvent(
                        index=index, delta=A.TextDelta(text=text)
                    ).model_dump(),
                )

            for call in calls:
                if text_open:
                    yield A.sse(
                        "content_block_stop",
                        A.ContentBlockStopEvent(index=index).model_dump(),
                    )
                    text_open = False
                    index += 1
                for frame in emit_call(call, index):
                    yield frame
                index += 1

            if hit:
                # Through the table, as the engine's own reason is: one name for one
                # condition, whichever layer noticed it.
                stop_reason = _STOP_REASONS["stop_sequence"]
                completed = True
                break  # `release` in the finally cancels anything still in flight
            if out.finished:
                completed = True
                stop_reason = _STOP_REASONS.get(out.finish_reason or "eog", "end_turn")

        # Release the tail: first whatever the stop filter withheld for a match that
        # never completed, then whatever the tool parser is still holding (a partial tag
        # that never completed). Filter before parser here too, so the last bytes go
        # through the same two stages in the same order as every byte before them.
        try:
            held = stopper.flush()
        except Exception:  # noqa: BLE001 - a held tail must not tear down the response
            held = ""
        trace, held = splitter.push(held)
        more, rest = splitter.flush()
        trace, held = trace + more, held + rest
        if trace:
            for frame in trace_frames(trace):
                yield frame
        for frame in close_trace():
            yield frame
        try:
            tail, calls = parser.push(held)
            flushed, more = parser.flush()
            tail, calls = tail + flushed, calls + more
        except Exception:  # noqa: BLE001
            tail, calls = held, []
        if tail:
            if not text_open:
                yield open_text()
                text_open = True
            yield A.sse(
                "content_block_delta",
                A.ContentBlockDeltaEvent(
                    index=index, delta=A.TextDelta(text=tail)
                ).model_dump(),
            )
        if text_open:
            yield A.sse(
                "content_block_stop", A.ContentBlockStopEvent(index=index).model_dump()
            )
            text_open = False
            index += 1
        for call in calls:
            for frame in emit_call(call, index):
                yield frame
            index += 1

        # No block at all (empty generation): Anthropic still sends one text block.
        if index == 0 and parser.n_calls == 0:
            yield open_text()
            yield A.sse(
                "content_block_stop", A.ContentBlockStopEvent(index=0).model_dump()
            )

        if parser.n_calls:
            stop_reason = "tool_use"

        yield A.sse(
            "message_delta",
            A.MessageDeltaEvent(
                delta=A.MessageDeltaBody(
                    stop_reason=stop_reason,
                    # As in the non-streaming body: named only when the delimiter is
                    # what ended the turn.
                    stop_sequence=(
                        stopper.matched if stop_reason == "stop_sequence" else None
                    ),
                ),
                usage={"output_tokens": n_completion},
            ).model_dump(),
        )
        yield A.sse("message_stop", A.MessageStopEvent().model_dump())
    except SafetyStopped as exc:
        yield A.sse("error", {"type": "error", "error": exc.body})
    finally:
        engine.release(request_id)
        if turn is not None:
            turn.finish()
        if record is not None:
            record(
                engine,
                n_prompt=n_prompt, n_completion=n_completion,
                cached_before=cached_before,
                t_submit=t_submit, t_first=t_first, model=model_name,
                outcome=outcome_of(completed),
            )
        if on_finished is not None:
            on_finished()
