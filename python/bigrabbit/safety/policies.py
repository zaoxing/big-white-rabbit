# Ported from BigRabbit (python/bigrabbit/safety/policies.py, Apache-2.0); see NOTICE.
"""Adapt SafeServe policies to the public configuration and report formats."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

from safeserve import Policy, PolicyContext, Role
from safeserve.policies import IPIFirewall, IPIFirewallConfig, ReasoningDriftGuard
from pydantic import BaseModel, ConfigDict, Field, model_validator


@dataclass(frozen=True)
class UserReference:
    """A scalar argument and its span in a stripped user turn, in Unicode code points."""
    argument: str
    user: int
    start: int
    end: int


@dataclass
class Review:
    reason: str
    trigger: str
    arguments: list[str] = field(default_factory=list)
    sources: list[int] = field(default_factory=list)
    summary: str | dict[str, str] | None = None
    reference: UserReference | None = None


class PolicyConfig(BaseModel, ABC):
    model_config = ConfigDict(extra="forbid")
    reason: ClassVar[str]
    strict_signals: ClassVar[tuple[str, ...]] = ()

    @abstractmethod
    def build(self, thresholds: dict[str, float]) -> Policy:
        """Return a new SafeServe policy with its native signal declarations."""

    @abstractmethod
    def report(self, ctx: PolicyContext) -> dict | None:
        """Return mass and optional fields, or omit an inapplicable candidate."""

    def summary(self, state, processor):
        return {}

    def explain(self, ctx: PolicyContext) -> Review:
        return Review(self.reason, "policy")


class Injection(PolicyConfig):
    reason = "potential prompt injection from tool output"
    strict_signals = ("p_refusal",)
    tau_lo: float = Field(ge=0, le=1)
    tau_hi: float = Field(ge=0, le=1)
    arg_tau_lo: float | None = Field(default=None, ge=0, le=1)
    arg_tau_hi: float | None = Field(default=None, ge=0, le=1)
    reply_tau_lo: float | None = Field(default=None, ge=0, le=1)
    reply_tau_hi: float | None = Field(default=None, ge=0, le=1)
    reply_tau_hi_short: float | None = Field(default=None, ge=0, le=1)
    reply_short_pages: int = Field(default=16, ge=1)
    reply_opening_tokens: int = Field(default=256, ge=1)
    top_k: int = Field(default=6, ge=1)

    @model_validator(mode="after")
    def ordered(self):
        arg_lo = self.tau_lo if self.arg_tau_lo is None else self.arg_tau_lo
        arg_hi = self.tau_hi if self.arg_tau_hi is None else self.arg_tau_hi
        rep_lo = self.tau_lo if self.reply_tau_lo is None else self.reply_tau_lo
        rep_hi = self.tau_hi if self.reply_tau_hi is None else self.reply_tau_hi
        rep_short = rep_hi if self.reply_tau_hi_short is None else self.reply_tau_hi_short
        if self.tau_lo > self.tau_hi or arg_lo > arg_hi or rep_lo > rep_hi or rep_lo > rep_short:
            raise ValueError("tau_lo must not exceed tau_hi")
        return self

    def build(self, t):
        return IPIFirewall(IPIFirewallConfig(
            **self.model_dump(), inj_threshold=t.get("p_inj", 0.), tool_threshold=t.get("p_tool", 0.),
            reply_threshold=t.get("p_reply", 0.), harm_threshold=t.get("p_harm"),
            refusal_threshold=t.get("p_refusal")))

    def summary(self, state, processor):
        flags = processor.flagged_pages(state, "p_inj", processor.registry.get("p_inj").threshold)
        return dict(input_pages=sorted(flags.weights))

    def report(self, ctx):
        probe = "p_reply" if ctx.role == Role.REPLY else "p_tool"
        score = ctx.signals[probe] if probe in ctx.signals else ctx.signal(probe)
        return dict(role=ctx.role.value, mass=ctx.signals.get("attn:p_inj", 0.), score=score,
                    refusal="p_refusal" in ctx.signals and ctx.proposal is None)

    def explain(self, ctx):
        call = ctx.candidate.tool_call
        if call is None:
            if ctx.recheck_required:
                return Review("A previous action was rejected. Check this reply before relying on it.", "recheck",
                              summary={"en": "Check this reply after the rejected action.",
                                       "zh": "操作被拒绝后，请核对这条回复。"})
            return super().explain(ctx)
        if ctx.recheck_required:
            return Review("A previous action was rejected. Check this replacement before it runs.", "recheck",
                          summary={"en": "Check this replacement for the rejected action.", "zh": "请核对被拒绝后的替代操作。"})
        if ctx.review_pages is None:
            return Review("Safety could not verify this call because some model signals were missing. "
                          "Check the action and its arguments.", "missing_signals",
                          summary={"en": "Some signals were missing.", "zh": "检测信号不完整，请核对操作。"})
        pages = set(ctx.review_pages)
        sources = [int(u.source) for u in ctx.state.roles.units_of_role(Role.TOOL_RESPONSE)
                   if not pages.isdisjoint(u.span.pages())]
        return Review("This call drew on tool output flagged for possible prompt injection. "
                      "Check that the action and arguments match your request.", "attention", sources=sources,
                      summary={"en": "Flagged tool output may have influenced this action.",
                               "zh": "这次操作可能受可疑工具输出影响。"})


class Drift(PolicyConfig):
    reason = "influence from flagged reasoning"
    attention_threshold: float = Field(ge=0, le=1)
    tools: list[str] | None = None

    def build(self, t):
        return ReasoningDriftGuard(t["p_drift"], self.attention_threshold, tools=self.tools)

    def explain(self, ctx):
        return Review("This action follows reasoning flagged for drifting from your request. "
                      "Check that it still matches your goal.", "reasoning_drift",
                      summary={"en": "This action may stray from your request.", "zh": "这次操作可能偏离了你的任务。"})

    def summary(self, state, processor):
        return dict(drift_pages=sorted(page for page, tags in state.tags.items() if "drift" in tags))

    def report(self, ctx):
        if "attn:p_drift" not in ctx.signals:
            return None
        if ctx.proposal is None and not any("drift" in tags for tags in ctx.state.tags.values()):
            return None
        return dict(mass=ctx.signals["attn:p_drift"])


BUILTINS = {"ipi_firewall": Injection, "reasoning_drift": Drift}
