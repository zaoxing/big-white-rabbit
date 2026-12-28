"""Most of Qwen4's experts left on the SSD.

The experts are over half of Qwen4-35B-A3B (16.9 of 29 GiB at 4 bits), and a token runs 8 of
each layer's 256. Each layer keeps a fixed number in memory, in the stacked layout mlx-lm
and the kernels already index, and reads an expert from the checkpoint over the one used
longest ago when a token is routed to one that is not there.

The cost is in the waiting: which experts a layer needs is only known once the layers before
it have run, so the GPU is asked for the routing layer by layer instead of being handed the
whole token, and a miss waits for the SSD. Long prompts use every expert of every layer:
they are computed one group of experts at a time, each read once per chunk.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm.models.qwen4_exp import layers

from . import qwen4_moe_kernels as kernels
from .qwen4_ngram import locate

logger = logging.getLogger(__name__)

_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
_PARTS = ("weight", "scales", "biases", "bias")
_readers = ThreadPoolExecutor(8, thread_name_prefix="bwr-experts")


class ExpertPool:
    """`capacity` of one layer's experts, in memory where the stacked weights were.

    Reads go straight into the arrays the GPU uses. MLX does not know they change, so
    `pending`, the last output computed from them, is finished before any slot is replaced.
    """

    def __init__(self, switch: Any, directory: Path, prefix: str, capacity: int, files: dict) -> None:
        self.capacity = capacity
        self.pending: Any = None
        self.uses = self.misses = 0
        self.bytes_on_disk = 0
        self._targets: list[tuple[int, int, int, np.ndarray]] = []  # file, offset, bytes per expert, pool
        self._arrays = []
        names = {f"{prefix}.{proj}.{part}": (proj, part)
                 for proj in _PROJECTIONS for part in _PARTS if part in getattr(switch, proj)}
        found = locate(directory, set(names))
        if missing := names.keys() - found.keys():
            raise ValueError(f"{directory} has no {min(missing)}; its experts cannot stay on disk")
        for name, (proj, part) in names.items():
            module = getattr(switch, proj)
            stacked = module[part]
            file, offset, info = found[name]
            each = int(np.prod(stacked.shape[1:])) * stacked.dtype.size
            start, end = info["data_offsets"]
            if tuple(info["shape"]) != stacked.shape or end - start != stacked.shape[0] * each:
                raise ValueError(f"{name} is not stored as the model lays it out; it cannot stay on disk")
            pool = mx.zeros((capacity, *stacked.shape[1:]), stacked.dtype)
            mx.eval(pool)
            module[part] = pool
            self._arrays.append(pool)
            if file not in files:
                files[file] = os.open(file, os.O_RDONLY)
            self._targets.append((files[file], offset, each, np.frombuffer(memoryview(pool), np.uint8)))
            self.bytes_on_disk += (stacked.shape[0] - capacity) * each
        experts = stacked.shape[0]
        self._slot_of = np.full(experts, -1, np.int64)
        self._slot_of[:capacity] = self._owner = np.arange(capacity)
        self._used = np.zeros(capacity, np.int64)
        self._clock = 0
        self._read(self._owner, self._owner)

    def slots(self, experts: np.ndarray) -> np.ndarray:
        """Where each of `experts` is in the pool, after reading the ones that were not."""
        needed = np.unique(experts)
        self._clock += 1
        at = self._slot_of[needed]
        self._used[at[at >= 0]] = self._clock
        missing = needed[at < 0]
        if missing.size:
            if needed.size > self.capacity:
                raise ValueError(f"{needed.size} experts at once do not fit a pool of {self.capacity}")
            if self.pending is not None:
                mx.eval(self.pending)
            oldest = np.argpartition(self._used, missing.size - 1)[: missing.size]
            self._slot_of[self._owner[oldest]] = -1
            self._owner[oldest], self._slot_of[missing], self._used[oldest] = missing, oldest, self._clock
            self._read(missing, oldest)
            self.misses += missing.size
        self.pending = None
        self.uses += needed.size
        return self._slot_of[experts]

    def _read(self, experts: np.ndarray, slots: np.ndarray) -> None:
        def one(job: tuple[int, int, tuple]) -> None:
            expert, slot, (fd, offset, each, pool) = job
            into = memoryview(pool[slot * each: (slot + 1) * each])
            if os.preadv(fd, [into], offset + expert * each) != each:
                raise OSError("short read of an expert from the checkpoint")

        # One read per tensor of each expert: they are apart in the file.
        list(_readers.map(one, [(e, s, t) for e, s in zip(experts.tolist(), slots.tolist())
                                for t in self._targets]))


class DiskSparseMoeBlock(layers.SparseMoeBlock):
    """`SparseMoeBlock` over an `ExpertPool`: the same experts, the same weights."""

    def __call__(self, x: mx.array) -> mx.array:
        pool, plan, k = self._pool, self._plan, self.top_k
        if plan is not None and kernels.takes(plan, x) and x.shape[0] * x.shape[1] * k <= pool.capacity:
            indices, scores = kernels.route(plan, x)
            slots = mx.array(pool.slots(np.array(indices)).astype(np.uint32))
            out = kernels.apply(plan, x, slots, scores)
        else:
            logits = self.gate(x.astype(mx.float32))
            idx = mx.stop_gradient(mx.argpartition(-logits, k - 1, axis=-1)[..., :k])
            w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
            out = self._routed(x, np.array(idx), w).astype(x.dtype)
            out = out + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        pool.pending = out
        return out

    def _routed(self, x: mx.array, idx: np.ndarray, w: mx.array) -> mx.array:
        """mlx-lm's `(switch_mlp(x, idx) * w).sum()`. Not always to the bit: it computes rows
        in the order of their experts, and here that is the order of the experts' slots."""
        pool = self._pool
        needed = np.unique(idx)
        if needed.size <= pool.capacity:
            return (self.switch_mlp(x, mx.array(pool.slots(idx))) * w[..., None]).sum(axis=-2)
        # More experts than fit: take them a pool at a time, each with the (row, expert) pairs it
        # serves, and put the outputs where the one call would have.
        expert_of, flat = idx.reshape(-1), x.reshape(-1, x.shape[-1])
        out = None
        for start in range(0, needed.size, pool.capacity):
            pairs = np.flatnonzero(np.isin(expert_of, needed[start: start + pool.capacity]))
            slots = mx.array(pool.slots(expert_of[pairs]))
            y = self.switch_mlp(flat[mx.array(pairs // idx.shape[-1])], slots[:, None])[:, 0]
            if out is None:
                out = mx.zeros((expert_of.size, y.shape[-1]), y.dtype)
            out[mx.array(pairs)] = y
            mx.eval(out)
        return (out.reshape(*idx.shape, -1) * w[..., None]).sum(axis=-2)


def keep_on_disk(model: Any, directory: Path, capacity: int) -> int:
    """Give each layer of a lazily loaded model a pool of `capacity` experts; returns the bytes left on disk."""
    files: dict[Path, int] = {}
    saved = 0
    for i, layer in enumerate(model.model.layers):
        block = layer.mlp
        if type(block) is not layers.SparseMoeBlock:
            raise ValueError(f"layer {i}'s experts are a {type(block).__name__}; they cannot stay on disk")
        pool = ExpertPool(block.switch_mlp, directory, f"model.layers.{i}.mlp.switch_mlp", capacity, files)
        # _plan: qwen4_moe_kernels.Plan once mlx_qwen4.speed_up has checked the kernels.
        block.__class__, block._pool, block._plan = DiskSparseMoeBlock, pool, None
        saved += pool.bytes_on_disk
    return saved


def stats(model: Any) -> dict[str, int] | None:
    """Expert uses and reads so far, or None if every expert is in memory."""
    pools = [p for layer in model.model.layers if (p := getattr(layer.mlp, "_pool", None)) is not None]
    if not pools:
        return None
    return {"capacity": pools[0].capacity, "uses": sum(p.uses for p in pools),
            "misses": sum(p.misses for p in pools)}
