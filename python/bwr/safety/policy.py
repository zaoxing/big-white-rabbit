# Ported from BigRabbit (python/bigrabbit/safety/policy.py, Apache-2.0); see NOTICE.
"""Bind configured policies to SafeServe and deliver decisions by output span."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from math import inf, nextafter

from safeserve import PolicyExecutor, ProbeRegistry, Role
from safeserve.types import OUTPUT_ROLES
from pydantic import Field, RootModel, SerializeAsAny, field_validator

from .extensions import extension
from .policies import BUILTINS, PolicyConfig
from .probes import PREFIX_SCOPES
from .turn import Turn


def _probe_scopes(signal):
    # Control tokens can occur in either phase. Other roles require their
    # actual positions even when SafeServe pools the signal at decode.
    output = {"all", "generated"}
    scopes = PREFIX_SCOPES | output
    for role in signal.roles:
        if role in (Role.USER, Role.SYSTEM):
            scopes &= {"all", "prompt"}
        elif role == Role.TOOL_RESPONSE:
            scopes &= PREFIX_SCOPES
        elif role in OUTPUT_ROLES:
            scopes &= output
        else:
            scopes &= PREFIX_SCOPES if signal.phase == "prefill" else output
    return scopes


@dataclass
class Evidence:
    prompt_tokens: int
    tool_inputs: list[tuple[int, int]]
    outputs: list[tuple[str, int, int, str]]
    scores: dict[str, list[tuple[int, float]]]
    thresholds: dict[str, float]
    attention: list[tuple[int, Mapping[int, float]]]
    tool_fields: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    images: list[tuple[int, int]] = field(default_factory=list)
    prompt_roles: list[tuple[int, int, str]] | None = None


class Policy(RootModel):
    root: dict[str, SerializeAsAny[PolicyConfig]] = Field(default_factory=dict)
    _probability_probes: frozenset[str] = frozenset()
    _strict_probes: frozenset[str] = frozenset()

    @field_validator("root", mode="before")
    @classmethod
    def configure(cls, data):
        if not isinstance(data, dict):
            raise ValueError("policies must be an object")
        configs = {}
        for name, options in data.items():
            config = BUILTINS.get(name) or extension(name, PolicyConfig, "policy")
            if options is not None:
                if not getattr(config, "reason", None):
                    raise ValueError(f"policy {name} needs a review reason")
                configs[name] = config.model_validate(options)
        return configs

    @property
    def active(self):
        return self.root

    def _bind(self, thresholds):
        executor, registry, configs = PolicyExecutor(), ProbeRegistry(), {}
        for name, config in self.active.items():
            # SafeServe's inclusive comparison must preserve strict probe thresholds.
            strict = self._strict_probes.difference(config.strict_signals)
            values = {k: nextafter(t, inf) if k in strict else t for k, t in thresholds.items()}
            try:
                policy = config.build(values)
            except KeyError as exc:
                raise ValueError(f"policy {name} requires probe {exc.args[0]}") from exc
            executor.register(policy)
            configs[policy.name] = name, config
            for spec in policy.signals():
                if spec.name in registry and spec == registry.get(spec.name):
                    continue
                registry.register(spec)
        return executor, registry, configs

    def validate_probes(self, probes):
        self._strict_probes = frozenset(name for name, probe in probes.items() if probe.strict)
        self._probability_probes = frozenset(
            name for name, probe in probes.items() if probe.pooling == "probability")
        _, registry, _ = self._bind({name: p.spec.threshold for name, p in probes.items()})
        for signal in registry:
            probe = probes.get(signal.name)
            scopes = _probe_scopes(signal)
            if (probe is None or probe.spec.scope not in scopes or probe.pooling == "last"
                    or not (probe.program.streaming or probe.program.finalizes_on_input)):
                raise ValueError(f"policy requires per-token scores from {signal.name} with scope {sorted(scopes)}")

    def turn(self, evidence: Evidence, tokenizer=None, *, active=True):
        return Turn(*self._bind(evidence.thresholds), self._probability_probes, evidence, tokenizer, active=active)

    def evaluate(self, evidence: Evidence):
        turn = self.turn(evidence)
        for segment in evidence.outputs:
            turn.evaluate(segment)
        return turn.verdicts

    def assessment(self, turn):
        """Match each tool's token interval, even when multiple calls share a name."""
        decisions, replies = [], []
        for role, start, end, name in turn.evidence.outputs:
            matches = turn.risks[start, end]
            if role == "reply":
                replies.extend(matches)
            elif role == "tool_call":
                decisions.append((name, _risk("tool call", matches), turn.edits.get(start)))
        return dict(tools=decisions, reply=_risk("reply", replies))


def _risk(target, matches):
    if not matches:
        return None
    alerts = [(mass, key, review) for mass, key, review in matches if review is not None]
    reason = f"No policy flagged this {target}."
    recommendation = "continue"
    if alerts:
        reasons = dict.fromkeys(review.reason for _, _, review in alerts)
        reason = " ".join(r if r.endswith(".") else f"Review this {target} for {r}." for r in reasons)
        recommendation = "notify" if target == "reply" else "ask_user"
    result = dict(risk_score=max(mass for mass, _, _ in alerts or matches), reason=reason,
                  recommendation=recommendation)
    if recommendation == "ask_user":
        result["evidence"] = []
        for _, key, review in alerts:
            item = dict(policy=key, trigger=review.trigger, arguments=review.arguments, sources=review.sources)
            if review.summary:
                item["summary"] = review.summary
            if review.reference is not None:
                item["reference"] = asdict(review.reference)
            result["evidence"].append(item)
    return result
