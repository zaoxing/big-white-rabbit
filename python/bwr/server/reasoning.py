"""Separate a thinking model's `<think>` block from its answer.

Thinking stays OFF unless a request asks for it: rendered with `enable_thinking=False`
as before, output untouched. A request that opts in gets the trace in its protocol's own
field instead of as text at the head of the answer, where the tool-call parser and every
client would trip over it.
"""

from __future__ import annotations

from typing import Any

from ..engine.config import partial_stop_len

OPEN, CLOSE = "<think>", "</think>"


def wants_reasoning(effort: str | None, template_kwargs: dict[str, Any] | None = None) -> bool:
    """The template switch wins where a client sends both; it is the explicit one."""
    explicit = (template_kwargs or {}).get("enable_thinking")
    if isinstance(explicit, bool):
        return explicit
    return effort is not None and effort != "none"


class ReasoningSplitter:
    """`push(text) -> (reasoning, answer)`, holding back only a tag still in doubt.

    Whether the block is already open depends on the template: Qwen3 lets the model write
    `<think>`, Qwen3.5 and later end the prompt with it. A model that does not think
    never writes the tag, and everything it says is answer.
    """

    def __init__(self, enabled: bool, prompt: str = "") -> None:
        self._state = "off"
        if enabled:
            self._state = "in" if prompt.rstrip().endswith(OPEN) else "before"
        self._held = ""
        self._trim = True   # newlines around the tags are layout, not content

    def push(self, text: str) -> tuple[str, str]:
        if self._state == "off":
            return "", text
        self._held += text
        reasoning = ""
        if self._state == "before":
            body = self._held.lstrip()
            if len(body) < len(OPEN) and OPEN.startswith(body):
                return "", ""
            if body.startswith(OPEN):
                self._held, self._state = body[len(OPEN):], "in"
            else:
                self._state = "off"
                return "", self._take()
        if self._state == "in":
            end = self._held.find(CLOSE)
            if end < 0:
                keep = partial_stop_len(self._held, (CLOSE,))
                # Trailing newlines may turn out to be the ones before the closing tag.
                cut = len(self._held[: len(self._held) - keep].rstrip("\n"))
                reasoning, self._held = self._held[:cut], self._held[cut:]
                return self._lead(reasoning), ""
            reasoning = self._lead(self._held[:end].rstrip("\n"))
            self._held, self._state, self._trim = self._held[end + len(CLOSE):], "after", True
        answer = self._lead(self._take())
        if answer:
            self._state = "off"
        return reasoning, answer

    def flush(self) -> tuple[str, str]:
        held = self._take()
        if self._state == "in":
            return self._lead(held), ""
        return "", held if self._state == "before" else ""

    def _take(self) -> str:
        held, self._held = self._held, ""
        return held

    def _lead(self, text: str) -> str:
        if self._trim:
            text = text.lstrip("\n")
            self._trim = not text
        return text


def split_reasoning(text: str, enabled: bool, prompt: str = "") -> tuple[str, str]:
    """One-shot form, through the same state machine as the streams."""
    splitter = ReasoningSplitter(enabled, prompt)
    a, b = splitter.push(text), splitter.flush()
    return a[0] + b[0], a[1] + b[1]
