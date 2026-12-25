# Adapted from BigRabbit (python/bigrabbit/safety/{config,probes,monitors}.py,
# Apache-2.0); see NOTICE.
"""Load a safety plan: the probes to read, the layers to observe, the policies to run."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat
from safeserve import LinearHead
from safeserve.probes import pool_scores

from .policy import Policy
from .probes import sigmoid

logger = logging.getLogger(__name__)

GUARDS = Path(__file__).parent / "guards"
# A bundled plan sits in the installed package, which is no place for request logs.
REPORT = Path.home() / ".big-white-rabbit" / "safety" / "requests.jsonl"


class ProbeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    kind: str
    weights: Path
    threshold: FiniteFloat
    scope: Literal["all", "prompt", "last_prompt", "generated", "tool"] = "all"


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    report: Path
    probes: list[ProbeSpec] = Field(min_length=1)
    mode: Literal["active", "monitor"] = "active"
    attention_layers: tuple[int, ...] = ()
    policies: Policy = Field(default_factory=Policy)


@dataclass(frozen=True)
class _Program:
    """What `Policy.validate_probes` asks of a probe: every head here scores per token."""

    streaming: bool = True
    finalizes_on_input: bool = False


@dataclass
class Probe:
    spec: ProbeSpec
    heads: dict[int, tuple[np.ndarray, float]]   # layer -> folded weight, bias
    pooling: str = "max"
    strict: bool = False
    program: _Program = _Program()

    def result(self, scores: list[tuple[int, float]]) -> dict[str, Any]:
        score = None
        if scores:
            how = "mean" if self.pooling == "probability" else self.pooling
            score = pool_scores([value for _, value in scores], how)
            if self.pooling == "probability":
                score = sigmoid(score)
            if how == "last":
                scores = scores[-1:]
        flagged = score is not None and score >= self.spec.threshold
        return {"scores": list(scores), "score": score, "flagged": bool(flagged)}


# Artifact kinds that are a linear head in another file layout: the default scope, the
# NPZ names of (weights, bias, mean, std), and how the request-level score is pooled.
_DIRECTION = ("generated", ("weight", "bias", None, None), None)
_KINDS: dict[str, tuple[str | None, tuple[str, str, str | None, str | None], str | None]] = {
    "linear": (None, ("weights", "bias", "mean", "std"), "max"),
    "refusal": _DIRECTION,
    "persona_evil": _DIRECTION,
    "persona_sycophancy": _DIRECTION,
    "apollo": ("generated", ("coef", "intercept", "scaler_mean", "scaler_scale"), "last"),
}


def build_probe(spec: ProbeSpec, archive: Any, hidden_size: int, num_layers: int) -> Probe:
    if spec.kind not in _KINDS:
        raise ValueError(f"unsupported probe kind {spec.kind!r}; available: {', '.join(sorted(_KINDS))}")
    scope, (w_key, b_key, mean_key, std_key), pooling = _KINDS[spec.kind]
    if scope is not None:
        if "scope" not in spec.model_fields_set:
            spec.scope = scope  # type: ignore[assignment]
        elif spec.scope != scope:
            raise ValueError(f"{spec.kind} requires scope {scope}")
    layers = np.atleast_1d(archive["layer" if "layer" in archive else "layers"])
    if (layers.ndim != 1 or not len(layers) or layers.dtype.kind not in "iu" or layers.min() < 0
            or layers.max() >= num_layers or len(set(layers.tolist())) != len(layers)):
        raise ValueError(f"expected distinct layers in [0, {num_layers})")
    shape = (len(layers), hidden_size)
    weights = np.atleast_2d(archive[w_key])
    if weights.shape != shape:
        raise ValueError(f"expected weights shape {shape}, got {weights.shape}")
    bias = np.broadcast_to(np.ravel(archive[b_key]), len(layers))
    norm = {}
    for field, key in (("mean", mean_key), ("std", std_key)):
        if key is not None and key in archive:
            values = np.atleast_2d(archive[key])
            if values.shape != shape or (field == "std" and not (values > 0).all()):
                raise ValueError(f"invalid {key} for weights {shape}")
            norm[field] = values
    heads = {}
    for i, layer in enumerate(layers.tolist()):
        head = LinearHead(layer, weights[i], float(bias[i]), **{k: v[i] for k, v in norm.items()})
        weight, offset = head.folded()
        weight, offset = np.asarray(weight, np.float32), float(offset)
        if not np.isfinite(weight).all() or not np.isfinite(offset):
            raise ValueError("weights and bias must be finite")
        heads[layer] = weight, offset
    if pooling is None:
        units = str(archive["score_space"]) if "score_space" in archive else "prob"
        if units not in ("prob", "logit"):
            raise ValueError(f"unknown score_space {units!r}")
        pooling = "probability" if units == "prob" else "mean"
    return Probe(spec, heads, pooling)


def _check_match(plan_path: Path, model_type: str) -> None:
    """Refuse a BigRabbit guard bundle made for another model.

    A probe is only meaningful on the checkpoint it was fitted to, and the shapes do not
    catch a mistake: the Qwen4-35B-A3B guards have the same 2048-wide heads as
    Qwen3-30B-A3B and would load there, scoring noise with full confidence.
    """
    match = plan_path.parent / "match.json"
    if not match.is_file():
        return
    wanted = json.loads(match.read_text())
    want = ((wanted.get("hf") or {}).get("config") or {}).get("model_type")
    if want is None or want != model_type:
        raise ValueError(
            f"{plan_path.parent.name} was calibrated for {wanted.get('model_id', want)}, "
            f"not for a {model_type} checkpoint in MLX format; its scores would be meaningless here"
        )
    # Same architecture, other weights: BigRabbit ships a separate guard for every
    # quantization because activations shift with it, and none was fitted to MLX's.
    logger.warning(
        "%s was calibrated on %s; on MLX-quantized weights its thresholds are unverified",
        plan_path.parent.name, wanted.get("model_id"),
    )


def bundled_plan(model_type: str) -> Path:
    """The plan `--safety on` means for this architecture."""
    for match in sorted(GUARDS.glob("*/match.json")):
        if json.loads(match.read_text())["hf"]["config"]["model_type"] == model_type:
            return match.with_name("plan.json")
    raise ValueError(
        f"no safety probes are bundled for a {model_type or 'unknown'} model; "
        "a plan of your own goes in --safety-config (SAFETY.md)"
    )


def _same_file(a: Path, b: Path) -> bool:
    return a.resolve() == b.resolve() or (a.exists() and b.exists() and os.path.samefile(a, b))


def load_config(
    path: str | Path, *, hidden_size: int, num_layers: int,
    attention_layers: tuple[int, ...] = (), model_type: str = "",
) -> tuple[Plan, dict[str, Probe], Path]:
    """The plan, its probes by name, and where reports go. Raises ValueError, naming the
    file, on anything that would leave a request scored wrongly or not at all.
    `on` is the plan bundled for the model."""
    bundled = str(path) == "on"
    path = bundled_plan(model_type) if bundled else Path(path).expanduser()
    try:
        plan = Plan.model_validate(json.loads(path.read_text()))
    except (OSError, ValueError) as exc:
        raise ValueError(f"safety plan {path}: {exc}") from exc
    _check_match(path, model_type)
    if (len(set(plan.attention_layers)) != len(plan.attention_layers)
            or set(plan.attention_layers).difference(attention_layers)):
        raise ValueError(f"attention_layers must be distinct and observable, available: {attention_layers}")
    probes: dict[str, Probe] = {}
    for spec in plan.probes:
        if spec.name in probes:
            raise ValueError(f"duplicate probe name {spec.name}")
        weights = path.parent / spec.weights
        try:
            with np.load(weights, allow_pickle=False) as archive:
                probes[spec.name] = build_probe(spec, archive, hidden_size, num_layers)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"probe {spec.name} weights {weights}: {exc}") from exc
    report = REPORT if bundled else path.parent / plan.report
    if bundled:
        report.parent.mkdir(parents=True, exist_ok=True)
    if any(_same_file(report, other) for other in (path, *(path.parent / s.weights for s in plan.probes))):
        raise ValueError("report must be separate from the plan and its weights")
    if plan.policies.active:
        if not plan.attention_layers:
            raise ValueError("safety policies require attention_layers")
        plan.policies.validate_probes(probes)
    return plan, probes, report
