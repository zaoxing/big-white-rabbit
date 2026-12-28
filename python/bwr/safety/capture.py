"""Read probe scores and page attention out of the MLX forward.

BigRabbit moves activations off the GPU through DMI's ring buffer, because on CUDA the
host cannot see device memory. On unified memory there is nothing to move: a tap adds
its result to the same lazy graph the token comes from, and numpy reads it in place.

Two taps, both installed on individual module INSTANCES (by swapping in a subclass), so
the weights, the parameter tree and other models of the same class are untouched:

- a decoder layer's input is the residual entering its attention block; it is projected
  onto the probe heads there and only the scalar scores are kept;
- an observed layer's attention weights are recomputed from the queries and keys it hands
  to `scaled_dot_product_attention`, since the fused kernel never materialises them.

Rows are keyed by ABSOLUTE token position. The engine runs one forward ahead of the token
it has emitted, and speculation rolls forwards back, so "the latest row" is never a safe
way to find anything.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

PAGE = 16
_active = threading.local()


def _instance_tap(obj: Any, call: Any) -> None:
    """Route `obj(...)` through `call(original, obj, ...)`, for this instance only."""
    base = type(obj)

    def __call__(self: Any, *args: Any, **kwargs: Any) -> Any:
        return call(base.__call__, self, *args, **kwargs)

    obj.__class__ = type(f"Observed{base.__name__}", (base,), {"__call__": __call__})


def _hook_sdpa(attn: Any) -> None:
    """Let an observed layer see the queries and keys its attention is computed from.

    The name lives in the module that defines the attention class, which every layer of
    that class shares; unobserved calls find no active observer and pass straight through.
    """
    scope = type(attn).__call__.__globals__
    original = scope.get("scaled_dot_product_attention")
    if original is None:
        raise ValueError(
            f"{type(attn).__name__} does not use scaled_dot_product_attention; "
            "its attention cannot be observed"
        )
    if getattr(original, "_bwr_observed", False):
        return

    def observed(queries: Any, keys: Any, values: Any, **kwargs: Any) -> Any:
        observe = getattr(_active, "observe", None)
        if observe is not None:
            observe(queries, keys, kwargs.get("cache"), kwargs["scale"])
        return original(queries, keys, values, **kwargs)

    observed._bwr_observed = True  # type: ignore[attr-defined]
    scope["scaled_dot_product_attention"] = observed


def model_layers(model: Any) -> list:
    return list(getattr(model, "language_model", model).layers)


def text_args(model: Any) -> Any:
    """The language model's config, wherever this architecture keeps it."""
    args = getattr(model, "language_model", model).args
    return getattr(args, "text", args)


def observable_layers(model: Any) -> tuple[int, ...]:
    """Layers whose cache keeps every key at its own position.

    Linear-attention layers have no keys at all, and a rotating (sliding-window) cache
    overwrites them out of order, so a page index would name the wrong tokens.
    """
    from mlx_lm.models.cache import CacheList, KVCache, make_prompt_cache

    def plain(cache: Any) -> bool:
        if isinstance(cache, CacheList):  # Qwen4: attention keys, then index keys
            return all(type(c) is KVCache for c in cache.caches)
        return type(cache) is KVCache

    return tuple(
        i for i, (layer, c) in enumerate(zip(model_layers(model), make_prompt_cache(model)))
        if plain(c) and hasattr(layer, "self_attn")
    )


class _Rows:
    """One request's rows, in position order."""

    def __init__(self) -> None:
        self.length = 0                       # tokens its cache holds
        # [start, length, holder, row]: rows `holder[0][row, :length]` from `start` on.
        # Never a slice of the MLX array: that is a new operation, and forcing it waits
        # for the forward queued in the meantime (measured: 3.7 ms of a 14.7 ms step).
        self.scores: list[list[Any]] = []
        # query position -> page masses, or (holder, row, keys) until first read
        self.attention: dict[int, Any] = {}


class Capture:
    """Taps on one model. Only the engine thread touches this."""

    def __init__(
        self,
        model: Any,
        heads: dict[int, tuple[np.ndarray, np.ndarray]],
        attention_layers: Sequence[int],
    ) -> None:
        import mlx.core as mx

        self._mx = mx
        self._heads = {i: (mx.array(w), mx.array(b)) for i, (w, b) in heads.items()}
        self._n_attention = len(attention_layers)
        self.rows: dict[int, _Rows] = {}
        self._rids: Sequence[int] | None = None
        self._last_only = False
        self._scores: Any = None
        self._mass: Any = None
        self._pending: list[Any] = []
        layers = model_layers(model)
        for i in self._heads:
            # With hyper-connections a layer carries several residual streams; what
            # enters its attention block is their mix.
            mixer = getattr(layers[i], "attn_hyper_connection", None)
            if mixer is not None:
                _instance_tap(mixer, self._mixer_tap(i))
            else:
                _instance_tap(layers[i], self._layer_tap(i))
        for i in attention_layers:
            attn = layers[i].self_attn
            if hasattr(attn, "indexer"):
                self._tap_sparse(attn)
            else:
                _hook_sdpa(attn)
                _instance_tap(attn, self._attention_tap)

    # --- taps -------------------------------------------------------------------

    def _project(self, index: int, x: Any) -> None:
        if self._rids is not None:
            weight, bias = self._heads[index]
            part = x.astype(self._mx.float32) @ weight + bias
            self._scores = part if self._scores is None else self._scores + part

    def _layer_tap(self, index: int) -> Any:
        def tap(call: Any, layer: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
            self._project(index, x)
            return call(layer, x, *args, **kwargs)

        return tap

    def _mixer_tap(self, index: int) -> Any:
        def tap(call: Any, mixer: Any, *args: Any) -> Any:
            out = call(mixer, *args)
            self._project(index, out[0])
            return out

        return tap

    def _tap_sparse(self, attn: Any) -> None:
        """Qwen4 attention: each query reads only the keys its index selected, through a
        kernel that leaves no weights behind. Take the rotated queries and the selection
        as they pass, the keys from the cache, and weigh the selected ones."""
        seen: dict[str, Any] = {}

        def rope(call: Any, module: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
            out = call(module, x, *args, **kwargs)
            seen.setdefault("queries", out)  # queries are rotated before keys
            return out

        def indexer(call: Any, module: Any, *args: Any, **kwargs: Any) -> Any:
            seen["selection"] = out = call(module, *args, **kwargs)
            return out

        def attention(call: Any, module: Any, x: Any, mask: Any = None, cache: Any = None) -> Any:
            seen.clear()
            out = call(module, x, mask, cache)
            if self._rids is not None:
                kv = cache[0]
                width = kv._idx if hasattr(kv, "_idx") else kv.offset
                self._observe(seen["queries"], kv.keys[:, :, :width], kv, module.scale, seen["selection"])
            seen.clear()
            return out

        _instance_tap(attn.rope, rope)
        _instance_tap(attn.indexer, indexer)
        _instance_tap(attn, attention)

    def _attention_tap(self, call: Any, attn: Any, *args: Any, **kwargs: Any) -> Any:
        if self._rids is None:
            return call(attn, *args, **kwargs)
        _active.observe = self._observe
        try:
            return call(attn, *args, **kwargs)
        finally:
            _active.observe = None

    def _observe(self, queries: Any, keys: Any, cache: Any, scale: float,
                 selection: Any = None) -> None:
        mx = self._mx
        if isinstance(keys, tuple):  # --mlx-kv-bits
            keys = mx.dequantize(*keys, group_size=cache.group_size, bits=cache.bits)
        length, width = queries.shape[2], keys.shape[2]
        n = 1 if self._last_only else length
        batch, heads, _, dim = queries.shape
        # Query heads that share a key head are its extra rows. Repeating the keys for
        # them instead copied the whole context, several times over, for every token.
        q = queries[:, :, length - n:].astype(mx.float32).reshape(batch, keys.shape[1], -1, dim)
        logits = (q * scale) @ keys.astype(mx.float32).swapaxes(-1, -2)
        logits = logits.reshape(batch, heads, n, width)
        # Built here rather than taken from the model: `mask` may be None, "causal" or
        # an array, and the rule is the same for all of them. Keys are right-aligned,
        # so a batched row's padding is whatever its own content does not reach.
        columns = mx.arange(width)[None, :]
        allowed = columns <= mx.arange(width - n, width)[:, None]
        pads = [width - (self.rows[r].length + length) for r in self._rids or ()]
        allowed = allowed[None] & (columns[None] >= mx.array(pads)[:, None, None])
        if selection is not None:
            picked, valid = (s[:, length - n:] for s in selection)
            # Unused slots point at an extra column that is then dropped.
            keep = mx.zeros((*picked.shape[:2], width + 1), dtype=mx.bool_)
            keep = mx.put_along_axis(keep, mx.where(valid, picked, width), mx.array(True), axis=-1)
            allowed = allowed & keep[..., :width]
        logits = mx.where(allowed[:, None], logits, -mx.inf)
        mass = mx.softmax(logits, axis=-1, precise=True).mean(axis=1) / self._n_attention
        self._mass = mass if self._mass is None else self._mass + mass

    # --- engine side ------------------------------------------------------------

    def start(self, rid: int) -> None:
        self.rows[rid] = _Rows()

    def drop(self, rid: int) -> None:
        self.rows.pop(rid, None)

    @contextmanager
    def forward(self, rids: Sequence[int], length: int, *, prefill: bool) -> Iterator[None]:
        """Attribute one forward of `length` tokens per row to `rids`, in row order.

        `prefill` keeps attention for the last position only: the queries before it
        explain prompt tokens, which nobody generated.
        """
        self._rids, self._last_only = rids, prefill
        self._scores = self._mass = None
        try:
            yield
            scores, mass = self._scores, self._mass
            score_holder, mass_holder = [scores], [mass]
            for i, rid in enumerate(rids):
                rows = self.rows[rid]
                first = rows.length
                rows.length += length
                if scores is not None:
                    rows.scores.append([first, length, score_holder, i])
                if mass is not None:
                    n = mass.shape[1]
                    for j in range(n):
                        query = rows.length - n + j
                        rows.attention[query] = (mass_holder, i, j)
            self._pending = [a for a in (scores, mass) if a is not None]
        finally:
            self._rids = None
            self._scores = self._mass = None

    def pending(self) -> list[Any]:
        """The last forward's arrays, to be evaluated in the same batch as its logits."""
        out, self._pending = self._pending, []
        return out

    def rewind(self, rid: int, length: int) -> None:
        """Forget every row at or past `length`: speculation rejected those tokens."""
        rows = self.rows[rid]
        while rows.scores and rows.scores[-1][0] >= length:
            rows.scores.pop()
        if rows.scores:
            last = rows.scores[-1]
            last[1] = min(last[1], length - last[0])
        for query in [q for q in rows.attention if q >= length]:
            del rows.attention[query]
        rows.length = min(rows.length, length)

    # --- monitor side -----------------------------------------------------------

    def scores(self, rid: int, start: int, end: int) -> np.ndarray:
        """Head scores for positions [start, end)."""
        blocks: list[np.ndarray] = []
        need = end
        for item in reversed(self.rows[rid].scores):
            if need <= start:
                break
            first, length, holder, row = item
            if first >= need:
                continue
            if first + length < need:
                break
            if not isinstance(holder[0], np.ndarray):
                holder[0] = np.array(holder[0])
            blocks.append(holder[0][row, max(start - first, 0): need - first])
            need = max(first, start)
        if need > start:
            raise ValueError(f"missing probe rows before position {need}")
        return np.concatenate(blocks[::-1]) if blocks else np.empty((0, 0), np.float32)

    def page_mass(self, rid: int, query: int, *, keep: bool = False) -> dict[int, float]:
        """How the token after `query` spread its attention over 16-token pages."""
        attention = self.rows[rid].attention
        if query not in attention:
            raise ValueError(f"missing attention at position {query + 1}")
        value = attention[query]
        if not isinstance(value, dict):
            holder, row, j = value
            if not isinstance(holder[0], np.ndarray):
                holder[0] = np.array(holder[0])
            mass = holder[0]
            # Content is right-aligned and this query sees nothing after itself.
            right = mass.shape[2] - (mass.shape[1] - 1 - j)
            weights = mass[row, j, right - (query + 1): right].astype(np.float64)
            pages = np.add.reduceat(weights, np.arange(0, len(weights), PAGE))
            if not np.isclose(pages.sum(), 1.0, atol=1e-3):
                raise ValueError(f"incomplete attention at position {query + 1}")
            value = {int(p): float(pages[p]) for p in np.flatnonzero(pages)}
        if keep:
            attention[query] = value
        else:
            del attention[query]
        return value

    # --- prefix cache -----------------------------------------------------------

    def snapshot(self, rid: int, length: int) -> tuple[Any, Any]:
        """What a prefix entry of `length` tokens must carry to be reused.

        A hit skips the prefill, and with it every row the probes would have read; a
        tool result scored on the first turn has to stay scored on the next one.
        """
        scores = self.scores(rid, 0, length) if self._heads else None
        mass = None
        if self._n_attention:
            mass = self.page_mass(rid, length - 1, keep=True)
        return scores, mass

    def install(self, rid: int, snapshot: tuple[Any, Any], length: int) -> None:
        scores, mass = snapshot
        rows = self.rows[rid]
        rows.length = length
        if scores is not None:
            whole = length == len(scores)
            rows.scores = [[0, length, [scores[None]], 0]]
        else:
            whole = True
        if mass is not None and whole:
            # Of a shortened entry the last query is not this one, and is not needed:
            # what follows is prefilled and brings its own.
            rows.attention = {length - 1: mass}
