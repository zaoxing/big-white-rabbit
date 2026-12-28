"""Load Qwen4 MoE checkpoints with the `qwen4_exp` model mlx-lm already has, and decode faster.

The two share every layer; mlx-lm (main, December 2026) only lacks the `qwen4_moe` name
and does not skip the vision tower where MLX conversions put it. Once an mlx-lm knows the
name itself, `prepare` does nothing.

`speed_up` changes how short steps (decode, speculative verify) are computed. A step is
thousands of small GPU operations, so what counts is how many there are and whether the GPU
waits for Python to queue them. The kernels (qwen4_kernels.py, qwen4_moe_kernels.py,
qwen4_linear_kernel.py) round differently from the operations they replace, mostly less;
everything else here is bit-identical. Prefill keeps mlx-lm's code.
"""

import json
import logging
from functools import cache, lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MODEL_TYPE = "qwen4_moe"
VISION = "model.vision_tower."


def register() -> bool:
    """Teach mlx-lm the name; False when this mlx-lm has no Qwen4 layers at all."""
    try:
        from mlx_lm.models import MODEL_REMAPPING, qwen4_exp
    except ImportError:
        return False
    if MODEL_TYPE in MODEL_REMAPPING:
        return True
    sanitize = qwen4_exp.Model.sanitize

    def text_only(self, weights):
        return sanitize(self, {k: v for k, v in weights.items() if not k.startswith(VISION)})

    qwen4_exp.Model.sanitize = text_only
    MODEL_REMAPPING[MODEL_TYPE] = "qwen4_exp"
    return True


def prepare(model_path: str) -> None:
    """Call before mlx-lm's load(). ValueError if `model_path` is a Qwen4 MoE this mlx-lm cannot run."""
    if register():
        return
    config = Path(model_path) / "config.json"
    if config.is_file() and json.loads(config.read_text()).get("model_type") == MODEL_TYPE:
        raise ValueError(
            f"{model_path} is a Qwen4 MoE model, which needs an mlx-lm newer than 0.32.2: "
            "pip install 'mlx-lm @ git+https://github.com/ml-explore/mlx-lm@main'"
        )


def load_from_disk(load: Any, model_path: str, *, tables: bool = False, experts: int = 0) -> tuple[Any, Any]:
    """mlx-lm's load() for a Qwen4, leaving on the SSD the n-gram tables (`tables`) and all but
    `experts` of each layer's experts (0 loads them all). Neither is read into memory first."""
    import mlx.core as mx

    option = "mlx_ngram_ssd" if tables else "mlx_expert_ssd"
    if not Path(model_path).is_dir():
        raise ValueError(f"{option} needs a local model directory; got {model_path}")
    text = json.loads((Path(model_path) / "config.json").read_text()).get("text_config") or {}
    if tables and not text.get("ple_layer_ids"):
        raise ValueError(f"mlx_ngram_ssd: {model_path} has no n-gram tables (only Qwen4 models do)")
    if experts:
        if not text.get("ple_layer_ids") or not text.get("num_experts"):
            raise ValueError(f"mlx_expert_ssd: {model_path} is not a Qwen4 MoE model")
        if experts < text["num_experts_per_tok"]:
            raise ValueError(
                f"mlx_expert_ssd: a token uses {text['num_experts_per_tok']} experts per layer; "
                f"{experts} in memory is too few")
    model, tokenizer = load(model_path, lazy=True)
    if tables:
        from .qwen4_ngram import keep_on_disk

        logger.info("n-gram tables stay on disk: %.1f GiB not loaded",
                    keep_on_disk(model, Path(model_path)) / 2**30)
    if experts and experts < text["num_experts"]:
        from .qwen4_experts import keep_on_disk as keep_experts

        logger.info("%d of each layer's %d experts in memory: %.1f GiB stay on disk", experts,
                    text["num_experts"], keep_experts(model, Path(model_path), experts) / 2**30)
    mx.eval(model.parameters())
    return model, tokenizer


def speed_up(model: Any, *, kernels: bool = True) -> bool:
    """Install the short-step paths on a loaded model; False if it is not a Qwen4."""
    try:
        import mlx.nn as nn
        from mlx_lm.models.qwen4_exp import layers
        from mlx_lm.models.qwen4_exp.model import Qwen4ExpModel
    except ImportError:
        return False
    trunk = getattr(model, "model", None)
    if type(trunk) is not Qwen4ExpModel:
        return False
    swap = _classes()
    residuals, blocks, linears = [trunk.hyper_connection_mixer], [], []
    for layer in trunk.layers:
        residuals += [layer.attn_hyper_connection, layer.mlp_hyper_connection]
        blocks.append(layer.mlp)
        linear = getattr(layer, "linear_attn", None)
        if linear is not None:
            linears.append(linear)
        for owner in (linear, layer.ple):
            c = getattr(owner, "conv1d", None)
            if type(c) is nn.Conv1d and c.weight.shape[2] == 1 and not c.padding and "bias" not in c:
                c.__class__ = swap[nn.Conv1d]
    if any(type(r) is not layers.GatedResidual for r in residuals):
        return True
    for group in (residuals, blocks, linears):
        for module in group:
            if (fast := swap.get(type(module))) is not None:
                module.__class__, module._plan = fast, None
    if kernels:
        from . import qwen4_kernels, qwen4_linear_kernel, qwen4_moe_kernels

        # The final mixer is the one residual without stream weights: check on a block's.
        for name, group, module, probe, check in (
            ("hyper-connection", residuals, qwen4_kernels, 1, _check_residual),
            ("expert", blocks, qwen4_moe_kernels, 0, _check_experts),
            ("linear-attention", linears, qwen4_linear_kernel, 0, _check_linear),
        ):
            if len(group) > probe and _works(name, group[probe], module, check):
                for member in group:
                    member._plan = module.plan(member)
    # Experts on disk make every layer wait for its routing: queueing ahead only adds a flush.
    trunk._ahead = not any(hasattr(block, "_pool") for block in blocks)
    trunk.__class__ = swap[Qwen4ExpModel]
    return True


def _works(name: str, layer: Any, kernels: Any, check: Any) -> bool:
    """Compile a kernel and compare it with the operations it replaces before serving with it."""
    import mlx.core as mx

    try:
        plan = kernels.plan(layer)
        if plan is None:
            return False
        if all(
            (mx.linalg.norm((got - want).astype(mx.float32))
             <= 0.05 * mx.linalg.norm(want.astype(mx.float32))).item()
            for got, want in check(layer, plan, kernels)
        ):
            return True
        logger.warning("Qwen4 %s kernel disagrees with mlx-lm on this GPU; not using it", name)
    except Exception as exc:  # noqa: BLE001 - the composed path always works
        logger.warning("Qwen4 %s kernel unavailable (%s); using mlx-lm's operations", name, exc)
    return False


def _noise(shape: tuple, dtype: Any, seed: int = 0) -> Any:
    import mlx.core as mx

    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


def _check_residual(layer: Any, plan: Any, kernels: Any) -> list[tuple]:
    from mlx_lm.models.qwen4_exp import layers

    streams = _noise((1, 1, 4 * plan.hidden), plan.dtype)
    got = kernels.step(plan, streams)
    written = kernels.step(plan, streams, got[:2])[2]
    return [*zip(got, layers.GatedResidual.__call__(layer, streams)),
            (written, layers._inject(streams, *got[:2]))]


def _check_experts(layer: Any, plan: Any, kernels: Any) -> list[tuple]:
    """`layer` already has the class that takes a plan, and no plan yet."""
    import mlx.core as mx

    x = _noise((1, 1, plan.hidden), plan.dtype)
    want = layer(x)
    mx.eval(want)
    layer._plan = plan
    try:
        return [(layer(x), want)]
    finally:
        layer._plan = None


def _check_linear(layer: Any, plan: Any, kernels: Any) -> list[tuple]:
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache
    from mlx_lm.models.qwen4_exp import layers

    x, cache = _noise((1, 1, layer.in_proj_z.weight.shape[1] * 32 // layer.in_proj_z.bits),
                      plan.dtype), ArraysCache(2)
    conv = cache[0] = _noise((1, 3, layer.conv_dim), plan.dtype, 1)
    state = cache[1] = _noise((1, layer.n_v, layer.dv, layer.dk), mx.float32, 2)
    want = layers.GatedDeltaNet.__call__(layer, x, None, cache)
    got_conv, got_state, y = kernels.step(plan, x, conv, state)
    return [(layer.out_proj(y), want), (got_conv, cache[0]), (got_state, cache[1])]


def _plain(linear: Any) -> bool:
    import mlx.nn as nn

    if "bias" in linear:
        return False
    return type(linear) is nn.Linear or (type(linear) is nn.QuantizedLinear and linear.mode == "affine")


@cache
def _compiled_mix(hc: int, width: int, lowrank: int, eps: float, down_q: Any, up_q: Any) -> Any:
    import mlx.core as mx
    import mlx.nn as nn

    def project(x: Any, weights: Any, quant: Any) -> Any:
        if quant is None:
            return x @ weights[0].T
        return mx.quantized_matmul(x, *weights, transpose=True, group_size=quant[0], bits=quant[1])

    def run(hyper: Any, norm: Any, down: Any, up: Any) -> Any:
        streams = (*hyper.shape[:-1], hc, width)
        normed = mx.fast.rms_norm(hyper.reshape(streams), None, eps=eps).reshape(hyper.shape) * norm
        low = project(normed, down, down_q)
        w = mx.sigmoid(project(nn.silu(low[..., :lowrank] / hc), up, up_q))
        mixed = (w.reshape(streams) * normed.reshape(streams)).mean(axis=-2)
        return mixed, 2 * mx.sigmoid(low[..., lowrank:] / hc)

    return mx.compile(run)


def _weights(linear: Any) -> tuple[tuple, tuple[int, int] | None]:
    if "scales" in linear:
        return (linear.weight, linear.scales, linear.biases), (linear.group_size, linear.bits)
    return (linear.weight,), None


@lru_cache(maxsize=1)
def _classes() -> dict[type, type]:
    """Subclasses to swap in per module, so models of other kinds are never touched."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.qwen4_exp import layers
    from mlx_lm.models.qwen4_exp.model import (
        Qwen4ExpModel,
        create_attention_mask,
        create_ssm_mask,
    )

    from . import qwen4_kernels, qwen4_linear_kernel, qwen4_moe_kernels

    class GatedResidual(layers.GatedResidual):
        """Returns what mlx-lm's does. Given the previous block's (output, stream weights) as
        `write`, adds them to the streams first and returns (input, weights, streams)."""

        def __call__(self, hyper: Any, write: Any = None) -> Any:
            plan = self._plan
            if plan is not None and qwen4_kernels.takes(plan, hyper, write):
                mixed, weights, hyper = qwen4_kernels.step(plan, hyper, write)
            else:
                if write is not None:
                    hyper = layers._inject(hyper, *write)
                out = self._composed(hyper)
                mixed, weights = out if self.use_combine else (out, None)
            if write is not None:
                return mixed, weights, hyper
            return (mixed, weights) if self.use_combine else mixed

        def _composed(self, hyper: Any) -> Any:
            down, up = self.input_mix_weight_down, self.input_mix_weight_up
            if hyper.shape[1] != 1 or not self.use_combine or not (_plain(down) and _plain(up)):
                return super().__call__(hyper)
            (down, down_q), (up, up_q) = _weights(down), _weights(up)
            run = _compiled_mix(self.hc, self.d, self.lowrank, self.hc_norm.eps, down_q, up_q)
            return run(hyper, self.hc_norm.weight, down, up)

    class Conv1d(nn.Conv1d):
        """A depthwise convolution with a single output step is a weighted sum."""

        def __call__(self, x: Any) -> Any:
            taps = self.weight.shape[1]
            if x.shape[1] != (taps - 1) * self.dilation + 1:
                return super().__call__(x)
            kernel = self.weight.squeeze(-1).T.astype(mx.float32)
            rows = x[:, :: self.dilation].astype(mx.float32)
            return (rows * kernel).sum(axis=1, keepdims=True).astype(x.dtype)

    class SparseMoeBlock(layers.SparseMoeBlock):
        def __call__(self, x: Any) -> Any:
            plan = self._plan
            if plan is not None and qwen4_moe_kernels.takes(plan, x):
                return qwen4_moe_kernels.step(plan, x)
            return super().__call__(x)

    class GatedDeltaNet(layers.GatedDeltaNet):
        def __call__(self, x: Any, mask: Any = None, cache: Any = None) -> Any:
            plan = self._plan
            if plan is None or not qwen4_linear_kernel.takes(plan, x, mask, cache):
                return super().__call__(x, mask, cache)
            cache[0], cache[1], y = qwen4_linear_kernel.step(plan, x, cache[0], cache[1])
            cache.advance(1)
            return self.out_proj(y)

    class Trunk(Qwen4ExpModel):
        """mlx-lm's layer loop for short steps, with two differences: a block's write to the
        streams waits for the next norm, which reads them anyway, and the GPU starts on the
        layers so far while Python builds the next ones."""

        def __call__(self, ids: Any, cache: Any = None, input_embeddings: Any = None) -> Any:
            if cache is None or ids.shape[0] * ids.shape[1] > max(qwen4_kernels.MAX_ROWS, ids.shape[0]):
                return super().__call__(ids, cache, input_embeddings)
            h = self.embed_tokens(ids) if input_embeddings is None else input_embeddings
            mask = create_attention_mask(h, cache=cache[self.first_attention][0])
            conv_mask = create_ssm_mask(h, cache=cache[self.first_linear])
            h, write = mx.tile(h, (1, 1, self.hc)), None
            for i, (layer, c) in enumerate(zip(self.layers, cache, strict=True)):
                if layer.ple is not None:
                    if write is not None:
                        h, write = layers._inject(h, *write), None
                    h = h + layer.ple(h, ids, c, mask=conv_mask)
                if write is None:
                    x, weights = layer.attn_hyper_connection(h)
                else:
                    x, weights, h = layer.attn_hyper_connection(h, write)
                if layer.layer_type == "linear_attention":
                    x = layer.linear_attn(x, conv_mask, c)
                else:
                    x = layer.self_attn(x, mask, c)
                x, weights, h = layer.mlp_hyper_connection(h, (x, weights))
                write = (layer.mlp(x), weights)
                # Every layer until the GPU has a queue, then every third (oMLX's schedule).
                if self._ahead and (i < 6 or i % 3 == 0):
                    mx.async_eval(h, *write)
            return self.hyper_connection_mixer(h, write)[0]

    return {layers.GatedResidual: GatedResidual, nn.Conv1d: Conv1d, Qwen4ExpModel: Trunk,
            layers.SparseMoeBlock: SparseMoeBlock, layers.GatedDeltaNet: GatedDeltaNet}
