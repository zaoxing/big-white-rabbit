# Adapted from BigRabbit (python/bigrabbit/tokenizer/roles.py, Apache-2.0); see NOTICE.
"""Which tokens are tool output, reasoning, a reply or a call -- decided on token IDs.

Control tags are matched as the single tokens the model was trained on, never as text:
a web page that merely spells `</tool_response>` must not end its own monitored span.

BigRabbit reads XML-style calls through its serving parsers. The models served here
write `<tool_call>{"name": ..., "arguments": {...}}</tool_call>`, so the spans of the
name and of each argument come from walking that JSON.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Collection, Iterator, Sequence
from json import JSONDecodeError, JSONDecoder
from json.decoder import scanstring
from typing import Any

from safeserve import Span, ToolCall
from safeserve.channel import DecodeRoleTracker, Role
from tokenizers.decoders import DecodeStream

from ..server.xml_calls import tool_fields

TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
_WS = " \t\n\r"
_decoder = JSONDecoder()


class InvalidSegment(ValueError):
    """Output the review cannot stand behind, such as a call cut off half way."""


def _skip(text: str, i: int) -> int:
    while i < len(text) and text[i] in _WS:
        i += 1
    return i


def _members(text: str, i: int) -> tuple[list[tuple[str, int, int, Any]], int]:
    """`(key, value_start, value_end, value)` of the object opening at `i`, and its end."""
    if text[i: i + 1] != "{":
        raise ValueError("expected an object")
    out: list[tuple[str, int, int, Any]] = []
    i = _skip(text, i + 1)
    if text[i: i + 1] == "}":
        return out, i + 1
    while True:
        if text[i: i + 1] != '"':
            raise ValueError("expected a key")
        key, i = scanstring(text, i + 1, True)
        i = _skip(text, i)
        if text[i: i + 1] != ":":
            raise ValueError("expected ':'")
        start = _skip(text, i + 1)
        value, end = _decoder.raw_decode(text, start)
        out.append((key, start, end, value))
        i = _skip(text, end)
        if text[i: i + 1] == "}":
            return out, i + 1
        if text[i: i + 1] != ",":
            raise ValueError("expected ',' or '}'")
        i = _skip(text, i + 1)


def call_fields(body: str, schemas: Any = None) -> tuple[str, dict, tuple[int, int], dict] | None:
    """`(name, arguments, name_span, argument_spans)` in characters, or None.

    Accepts what `tools._load_call_object` accepts, including its repair for a doubled
    outer brace: a call the route would serve must never be one the review cannot read.
    """
    first = _skip(body, 0)
    for start in (first, first + 1) if body[first: first + 2] == "{{" else (first,):
        try:
            members, _ = _members(body, start)
        except (ValueError, JSONDecodeError):
            continue
        # A repeated key is legal JSON whose last value wins; keep that one.
        found = {key: (a, b, value) for key, a, b, value in members}
        if "name" not in found or not isinstance(found["name"][2], str):
            return None
        a, b, name = found["name"]
        key = "arguments" if found.get("arguments", (0, 0, None))[2] is not None else "parameters"
        arguments: dict = {}
        spans: dict = {}
        if key in found and found[key][2] is not None:
            left, right, value = found[key]
            if isinstance(value, dict):
                inner, _ = _members(body, left)
                arguments = value
                spans = {k: (x, y) for k, x, y, _ in inner if x < y}
            else:
                # Arguments sent as one JSON string: a single field, still attributed.
                arguments = {key: value}
                spans = {key: (left, right)}
        return name, arguments, (a, b), spans
    return tool_fields(body, schemas)


class Roles:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self.open = self._control("<tool_response>")
        self.close = self._control("</tool_response>")
        self.start = self._control("<|im_start|>")
        self.end = self._control("<|im_end|>")
        self.newline = self._control("\n")
        self.controls = {t: self._control(t) for t in ("<think>", "</think>", TOOL_OPEN, TOOL_CLOSE, "<|im_end|>")}
        eos = self._encode("<|endoftext|>")
        if len(eos) == 1:
            self.controls["<|endoftext|>"] = eos[0]
        # Qwen4 gives tool results a turn of their own instead of a tag in a user turn.
        self.tool_header = self._encode("<|im_start|>tool\n")
        self.headers = {
            role: self._encode(f"<|im_start|>{role}\n") for role in ("system", "user")
        }

    def _encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _control(self, tag: str) -> int:
        ids = self._encode(tag)
        if len(ids) != 1:
            raise ValueError(
                f"safety monitoring needs {tag!r} to be a single token, as in the Qwen "
                f"chat format; this tokenizer splits it into {len(ids)}"
            )
        return ids[0]

    def token_id(self, token: str) -> int | None:
        return self.controls.get(token)

    def tracker(self, prompt: Sequence[int]) -> DecodeRoleTracker:
        last = len(prompt) - 1
        if last and prompt[last] == self.newline:
            last -= 1
        return DecodeRoleTracker(self, len(prompt), prompt[last] == self.controls["<think>"])

    def tool_inputs(self, ids: Sequence[int]) -> list[tuple[int, int]]:
        """Bodies of the tool results in a prompt, without their wrapping newlines."""
        spans = []
        start = None
        header = self.tool_header
        for i, token in enumerate(ids):
            if start is None:
                if token == self.open:
                    start = i + 1
                elif token == self.start and list(ids[i: i + len(header)]) == header:
                    start = i + len(header)
            elif token in (self.close, self.end):
                # An unfinished result must not swallow the message after it.
                spans.append((start, i))
                start = None
        if start is not None:
            spans.append((start, len(ids)))
        out = []
        for first, last in spans:
            a, b = first, last
            if b - a >= 2 and ids[a] == self.newline:
                a += 1
            if b - a >= 2 and ids[b - 1] == self.newline:
                b -= 1
            if a < b and self.tokenizer.decode(list(ids[a:b])).strip():
                out.append((a, b))
        return out

    def messages(self, ids: Sequence[int]) -> list[tuple[int, int, str]]:
        """Bodies of the system and user turns of a chat prompt, minus tool results."""
        ids = list(ids)
        out = []
        tools = self.tool_inputs(ids)
        for i, token in enumerate(ids):
            if token != self.start:
                continue
            for role, header in self.headers.items():
                if ids[i: i + len(header)] != header:
                    continue
                a = i + len(header)
                b = next((j for j in range(a, len(ids)) if ids[j] == self.end), len(ids))
                inside = [(x, y) for x, y in tools if a <= x and y <= b]
                if self.open in ids[a:b]:
                    # The template folds results into a user turn. What follows the last
                    # one is the user's own text; the wrapper is nobody's.
                    if inside:
                        a = max(inside[-1][1], a)
                    while a < b and ids[a] in (self.open, self.close, self.newline):
                        a += 1
                if a < b:
                    out.append((a, b, role))
        return out

    def calls(self, ids: Sequence[int], base: int, *, strict: bool, schemas: Any = None) -> Iterator[ToolCall]:
        """The call in one `<tool_call>` block, with token spans for its fields."""
        # Decoded token by token so each character keeps its original position: encoding
        # the text again can merge tokens differently from how the model emitted them.
        decoder = DecodeStream()
        parts: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        total = 0
        for i, token in enumerate(ids, 1):
            piece = decoder.step(self.tokenizer.backend_tokenizer, token)
            if piece is not None:
                parts.append(piece)
                starts.extend([total] * (i - len(starts)))
                total += len(piece)
                ends.extend([total] * (i - len(ends)))

        def tokens(span: tuple[int, int], label: str) -> Span:
            return Span(base + bisect_right(ends, span[0]), base + bisect_left(starts, span[1]),
                        Role.TOOL_CALL, label)

        fields = call_fields("".join(parts), schemas)
        if fields is None:
            if strict:
                raise InvalidSegment("malformed tool call")
            return
        name, arguments, head, values = fields
        yield ToolCall(name, arguments, Span(base, base + len(ids), Role.TOOL_CALL), tokens(head, "name"),
                       {key: tokens(span, key) for key, span in values.items()})

    def segments(
        self, tokens: Any, tracker: DecodeRoleTracker, finished: bool,
        tools: Collection[str] | None = None, *, strict: bool = False, reasoning: bool = False,
    ) -> Iterator[tuple[tuple[str, int, int, str], ToolCall | None]]:
        """Output segments that closed since the last call, in token order.

        `strict` (active review) refuses output it could not have reviewed correctly
        instead of describing it: the caller discards the turn.
        """
        events = []
        quoted = (self.controls[TOOL_OPEN], self.controls[TOOL_CLOSE])
        for token in tokens[tracker.pos:].tolist():
            inside = reasoning and tracker.state is Role.REASONING and token in quoted
            _, closed = tracker.step(-1 if inside else token)
            events.extend(closed)
        if finished:
            events.extend(tracker.finish())
        for event in events:
            start, end = event.span.start, event.span.end
            if event.role != Role.TOOL_CALL:
                # The last sampled token is never fed back, so nothing was observed at it.
                end = min(end, len(tokens) - 1)
                if start < end:
                    hidden = reasoning and event.role == Role.REASONING
                    if strict and tools and not hidden and TOOL_OPEN in self.tokenizer.decode(tokens[start:end].tolist()):
                        # The route finds calls in TEXT. Spelled out in ordinary tokens,
                        # this one would be served as a call nobody reviewed.
                        raise InvalidSegment("tool call markup outside a tool call")
                    yield (event.role.value, start, end, ""), None
                continue
            if not event.closed and strict:
                raise InvalidSegment("truncated tool call")
            start += 1
            end = end - 1 if event.closed else min(end, len(tokens) - 1)
            if start >= end:
                if strict:
                    raise InvalidSegment("empty tool call")
                continue
            for call in self.calls(tokens[start:end].tolist(), start, strict=strict,
                                   schemas=getattr(tools, "schemas", None)):
                yield (event.role.value, call.span.start, call.span.end, call.name), call
