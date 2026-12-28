"""Qwen4's n-gram tables left on the SSD.

They are a third of Qwen4-35B-A3B (10.7 of 29 GiB at 4 bits), and a token reads 16 rows of
them, 72 bytes each. The rows are read from the checkpoint through a memory map, so macOS
keeps recent ones in otherwise free memory and drops them when anything else needs it.

The row numbers depend on the token just sampled, so the forward that uses it cannot be
queued before that token exists: this gives up part of the engine's lookahead.
"""

from __future__ import annotations

import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.qwen4_exp import layers

_PARTS = ("weight", "scales", "biases")
_DTYPES = {"U32": np.dtype("<u4"), "BF16": np.dtype("<u2"), "F16": np.dtype("<u2")}
# Rows per read task: page faults release the GIL inside numpy, so tasks run in parallel.
_ROWS_PER_TASK = 256


def locate(directory: Path, names: set[str]) -> dict[str, tuple[Path, int, dict]]:
    """(file, byte offset, header entry) of each named tensor found in a directory of safetensors."""
    found: dict[str, tuple[Path, int, dict]] = {}
    for file in sorted(directory.glob("model*.safetensors")):
        with file.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(size))
        for name in names & header.keys():
            found[name] = (file, 8 + size + header[name]["data_offsets"][0], header[name])
    return found


def _maps(directory: Path, names: set[str]) -> dict[str, tuple[np.ndarray, str]]:
    """Read-only maps of the named tensors in a directory of safetensors files."""
    found = locate(directory, names)
    if missing := names - found.keys():
        raise ValueError(
            f"{directory} does not store its n-gram tables one per head as an MLX conversion does "
            f"(no {min(missing)}); they cannot stay on disk")
    files: dict[Path, np.memmap] = {}
    maps = {}
    for name, (file, offset, info) in found.items():
        if info["dtype"] not in _DTYPES:
            raise ValueError(f"{name}: {info['dtype']} tables cannot stay on disk")
        data = files.setdefault(file, np.memmap(file, dtype=np.uint8, mode="r"))
        dtype = _DTYPES[info["dtype"]]
        size = int(np.prod(info["shape"])) * dtype.itemsize
        maps[name] = (data[offset: offset + size].view(dtype).reshape(info["shape"]), info["dtype"])
    return maps


class DiskNGramEmbedding(layers.NGramEmbedding):
    """`NGramEmbedding` whose tables are maps of the checkpoint; same rows, same values."""

    def _open(self, directory: Path, prefix: str) -> None:
        tables = self.ngram_embedding
        first = tables[0]
        if not all(
            type(t) is nn.QuantizedEmbedding and t.mode == "affine"
            and (t.bits, t.group_size) == (first.bits, first.group_size) for t in tables
        ):
            raise ValueError("only n-gram tables with one affine quantization can stay on disk")
        self._quant = {"group_size": first.group_size, "bits": first.bits}
        names = [[f"{prefix}.{h}.{part}" for part in _PARTS] for h in range(len(tables))]
        maps = _maps(directory, {n for row in names for n in row})
        self._tables = [[maps[n] for n in row] for row in names]
        self._pool = ThreadPoolExecutor(32, thread_name_prefix="bwr-ngram")
        self.ngram_embedding = []  # drops the only references to the unread tensors

    def __call__(self, ids: mx.array, cache: Any | None = None) -> mx.array:
        n, eos = self.ngram_size, self.eos_token_id
        if cache is not None and cache[3] is not None:
            prev = cache[3] ^ eos
        else:
            prev = mx.full((ids.shape[0], n - 1), eos, ids.dtype)
        history = mx.concatenate([prev, ids], axis=1)
        if cache is not None:
            cache[3] = layers._keep_last(history, n=n - 1, lengths=cache.lengths) ^ eos
        # The hash runs on the CPU: its result is needed there, and a GPU round trip costs more.
        with mx.stream(mx.cpu):
            tokens = self._ngram_tokens(history.astype(mx.int64))
            mixed, rows = tokens[0] * self._mults[0], []
            for s in range(1, n):
                mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
                lo = (s - 1) * self.heads_per_ngram
                rows.append(mixed[..., None] % self._sizes[lo: lo + self.heads_per_ngram])
            picked = np.array(mx.concatenate(rows, axis=-1))
        weight, scales, biases = self._read(picked)
        out = mx.dequantize(weight, scales, biases, **self._quant)
        return out.reshape(*ids.shape, -1)

    def _read(self, rows: np.ndarray) -> list[mx.array]:
        heads = rows.shape[-1]
        flat = rows.reshape(-1, heads)
        buffers = [np.empty((*flat.shape, a.shape[1]), a.dtype) for a, _ in self._tables[0]]

        def copy(head: int, start: int) -> None:
            part = slice(start, start + _ROWS_PER_TASK)
            for (table, _), buffer in zip(self._tables[head], buffers):
                buffer[part, head] = table[flat[part, head]]

        jobs = [self._pool.submit(copy, h, s)
                for h in range(heads) for s in range(0, len(flat), _ROWS_PER_TASK)]
        for job in jobs:
            job.result()
        out = []
        for buffer, (_, dtype) in zip(buffers, self._tables[0]):
            array = mx.array(buffer.reshape(*rows.shape, -1))
            out.append(array if dtype == "U32" else array.view(
                mx.bfloat16 if dtype == "BF16" else mx.float16))
        return out


def keep_on_disk(model: Any, directory: Path) -> int:
    """Swap a lazily loaded model's tables for maps of `directory`; returns the bytes left there."""
    saved = 0
    for i, layer in enumerate(model.model.layers):
        if layer.ple is None:
            continue
        embedding = layer.ple.ple_embedding
        saved += sum(t[part].nbytes for t in embedding.ngram_embedding for part in _PARTS if part in t)
        embedding.__class__ = DiskNGramEmbedding
        embedding._open(directory, f"model.layers.{i}.ple.ple_embedding.ngram_embedding")
    return saved
