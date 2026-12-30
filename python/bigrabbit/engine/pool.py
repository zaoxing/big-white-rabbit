"""Multi-model pool: discover, lazily load, LRU-evict.

Why this exists
===============

The server was one engine over one model for its whole life (see
`server/app.py`'s module docstring). That is the right shape for a dedicated
serving process, but it leaves every model-management surface in the web UI
with nothing to act on, and it means switching models is a process restart.

This adds the missing piece without changing that core bet: still one
process, still one decode thread per engine, still a direct call rather than
an IPC hop. The pool just owns more than one engine and decides which are
resident.

Residency policy
================

Loading a 27B is ~15-18 GiB of weights, so "keep them all warm" is not
available on a 64 GiB Mac. The pool holds a byte budget and evicts
least-recently-used engines until the incoming model fits:

- the budget comes from `host.probe()` (real unified memory), minus an OS
  reserve, unless the caller passes one
- eviction is strictly LRU by last *acquire*, not by load time, so a model
  being actively served is the last thing dropped
- an engine is never evicted while it has work in flight; the pool waits for
  it to drain rather than killing live requests

A model larger than the whole budget is refused at admission with an
actionable error, rather than loaded and then OOM-ing the process.

What the budget is NOT
======================

Measured on this machine: three 27B-class models "loaded" concurrently put
`resident_bytes` at 57.8 GiB while the process RSS was **2.2 GiB**. MLX mmaps
weights, so loading maps a file rather than filling RAM, and the OS pages
blocks in on demand.

So this accounting is a POLICY guardrail sized from file bytes, not a
measurement of memory in use. Two consequences worth knowing before tuning
it:

- The budget bounds how much weight data we are willing to have mapped, and
  how many engines exist (each does hold real KV cache and Metal buffers).
  It does not predict RSS.
- The true cost of over-admitting is page-cache thrash, not OOM. Alternating
  between two 27Bs that both "fit" re-pages ~15-18 GiB per switch and drifts
  throughput by ~25% -- measured while benchmarking quants earlier in this
  repo. Eviction therefore earns its keep even when RSS looks fine.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import tempfile
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .. import host
from .async_engine import AsyncEngine
from .config import EngineConfig

logger = logging.getLogger(__name__)

# Weights are not the whole cost: KV, activations and the Metal heap ride
# along. Reserve headroom so a model that "just fits" on paper does not push
# the process into swap.
_OS_RESERVE_BYTES = 4 * 1024**3
_LOAD_OVERHEAD = 1.15

_MLX_MARKER = "config.json"
_GGUF_SUFFIX = ".gguf"

#: Per-model `n_ctx` overrides, written beside the weights. Kept in the model
#: directory rather than a user-wide config for the same reason profiles are
#: (see server/profiles.py): a model directory that moves takes its settings
#: with it, and two servers over two directories cannot tread on each other.
_CTX_FILE = ".bigrabbit-context.json"
# Its name before the rename to BigRabbit: read when the new file is absent, never written.
_LEGACY_CTX_FILE = ".bwr-context.json"


@dataclass
class ModelEntry:
    """A model the pool can serve, loaded or not."""

    model_id: str
    path: Path
    kind: str  # "mlx" | "metal"
    size_bytes: int
    loaded: bool = False
    last_used: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "path": str(self.path),
            "kind": self.kind,
            "size_bytes": self.size_bytes,
            "loaded": self.loaded,
        }


@dataclass
class _Loaded:
    engine: AsyncEngine
    raw: Any
    entry: ModelEntry
    in_flight: int = 0
    drained: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.drained.set()


def discover(model_dir: str | Path) -> list[ModelEntry]:
    """Find servable models directly under `model_dir`.

    An MLX model is a directory holding `config.json`; a Metal model is a
    `.gguf` file. Nested MLX layouts (a `4-bit/` subdirectory, as some
    published repos use) are followed one level so the published shape works
    without the user reorganising their files.
    """
    root = Path(model_dir)
    out: list[ModelEntry] = []
    if not root.is_dir():
        return out
    for child in sorted(root.iterdir()):
        if child.name.startswith("."):
            continue
        if child.is_file() and child.suffix == _GGUF_SUFFIX:
            out.append(
                ModelEntry(child.stem, child, "metal", host.model_bytes(str(child)))
            )
            continue
        if not child.is_dir():
            continue
        if (child / _MLX_MARKER).is_file():
            out.append(
                ModelEntry(child.name, child, "mlx", host.model_bytes(str(child)))
            )
            continue
        # one level down: models/<name>/<variant>/config.json
        for grand in sorted(child.iterdir()):
            if grand.is_dir() and (grand / _MLX_MARKER).is_file():
                out.append(
                    ModelEntry(
                        f"{child.name}/{grand.name}",
                        grand,
                        "mlx",
                        host.model_bytes(str(grand)),
                    )
                )
    return out


class ModelPoolError(RuntimeError):
    """Admission refused: unknown model, or one that cannot ever fit."""


class ModelPoolBusy(ModelPoolError):
    """The pool is being rewritten (a context benchmark is reloading models
    at probe sizes) and will not admit a load until that finishes.

    A `ModelPoolError` so a caller that only knows the base class still
    catches it, and its own class so the request surfaces can answer 503 --
    "try again shortly" -- instead of the 400 an unknown model gets. The
    condition is temporary and nothing about the request is wrong.
    """


class ModelPool:
    """Owns the engines. One asyncio lock serialises load/evict."""

    def __init__(
        self,
        model_dir: str | Path,
        config: EngineConfig,
        *,
        budget_bytes: int | None = None,
        engine_factory: Callable[[ModelEntry, EngineConfig], Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.config = config
        self._entries: dict[str, ModelEntry] = {
            e.model_id: e for e in discover(model_dir)
        }
        self._loaded: OrderedDict[str, _Loaded] = OrderedDict()
        self._lock = asyncio.Lock()
        self._factory = engine_factory or _build_engine
        self._clock = 0.0
        if budget_bytes is not None:
            self.budget_bytes = budget_bytes
        else:
            caps = host.probe()
            self.budget_bytes = max(0, caps.mem_bytes - _OS_RESERVE_BYTES)
        self._ctx_overrides: dict[str, int] = _read_ctx_overrides(self.model_dir)
        # A model's trained context length cannot change while the server
        # runs, and /admin/api/models is polled every couple of seconds, so
        # the config.json read behind `native_ctx` happens once per model.
        self._native_cache: dict[str, int] = {}
        # Set while something (the context benchmark) is loading models at
        # geometries that must not serve. `acquire` refuses with
        # `ModelPoolBusy` for the duration; the maintainer itself goes
        # through `reload` / `resident`, which are not gated.
        self._maintenance: str | None = None

    # -- inspection --------------------------------------------------------

    def rescan(self) -> None:
        """Re-run discovery: pick up models added on disk, drop ones removed.

        A model whose files are gone is dropped from the list -- unless it is
        resident. An engine is never torn down by a scan: an unload goes
        through the normal drain-then-stop path, and the entry stays listed
        (and acquirable, since the mapped weights still serve) until that
        happens. The scan after the unload drops it.

        Removing the entry is what keeps a deleted model from being chosen:
        `resolve` on it answers "unknown model" instead of `acquire` reaching
        the engine constructor over a missing directory.
        """
        found = {e.model_id: e for e in discover(self.model_dir)}
        for mid in list(self._entries):
            if mid in found or mid in self._loaded:
                continue
            del self._entries[mid]
            self._native_cache.pop(mid, None)
        for mid, entry in found.items():
            if mid not in self._entries:
                self._entries[mid] = entry

    def list(self) -> list[dict[str, Any]]:
        for mid, entry in self._entries.items():
            entry.loaded = mid in self._loaded
        return [e.to_dict() for e in self._entries.values()]

    @property
    def loaded_ids(self) -> list[str]:
        return list(self._loaded)

    @property
    def resident_bytes(self) -> int:
        return sum(
            int(loaded.entry.size_bytes * _LOAD_OVERHEAD)
            for loaded in self._loaded.values()
        )

    def ctx_override(self, model_id: str) -> int | None:
        """The per-model `n_ctx` this pool will load `model_id` with, if any."""
        return self._ctx_overrides.get(model_id)

    def set_ctx_override(self, model_id: str, n_ctx: int | None) -> None:
        """Pin (or clear) the `n_ctx` future loads of `model_id` use.

        Takes effect on the model's next load, not on a resident engine: the
        KV geometry is fixed when the engine is built, so changing it under a
        live engine is not a thing that can be done. Callers that need the new
        value NOW unload first -- `reload()` does exactly that.

        Persisted immediately so a measured context window survives a restart.
        A failed write is logged and the in-process override still stands:
        losing the value on the next boot is better than failing a benchmark
        that already did the expensive part.
        """
        if n_ctx is None:
            self._ctx_overrides.pop(model_id, None)
        else:
            if n_ctx <= 0:
                raise ValueError(f"n_ctx must be positive, got {n_ctx}")
            self._ctx_overrides[model_id] = int(n_ctx)
        _write_ctx_overrides(self.model_dir, self._ctx_overrides)

    def native_ctx(self, model_id: str) -> int | None:
        """The model's own trained context length, or None if unreadable.

        Read from `config.json` for an MLX model, which costs a small file
        read and works whether or not the model is resident. A GGUF carries
        the same number in its metadata, but only llama.cpp parses it, so a
        Metal model answers only once it is loaded -- and None before that,
        rather than a guess the caller would have no way to distrust.

        A known value is cached: it cannot change while the server runs, and
        the models list that reports it is polled continuously. An unknown
        one is re-asked, so a GGUF answers as soon as it is resident.
        """
        cached = self._native_cache.get(model_id)
        if cached:
            return cached
        entry = self._entries.get(model_id)
        if entry is None:
            return None
        if entry.kind == "mlx":
            value = _native_ctx_from_config(entry.path)
        else:
            value = native_ctx_of(self.engine_for(model_id))
        if value:
            self._native_cache[model_id] = value
        return value

    @property
    def maintenance(self) -> str | None:
        """Why loads are refused right now, or None when they are not."""
        return self._maintenance

    def begin_maintenance(self, reason: str) -> None:
        """Refuse `acquire` until `end_maintenance`. One holder at a time."""
        if self._maintenance is not None:
            raise ModelPoolBusy(f"model pool is busy: {self._maintenance}")
        self._maintenance = reason

    def end_maintenance(self) -> None:
        self._maintenance = None

    def resident(self, model_id: str) -> AsyncEngine | None:
        """The AsyncEngine if resident, else None. No load, no LRU bump."""
        rec = self._loaded.get(model_id)
        return rec.engine if rec is not None else None

    async def reload(
        self, model_id: str, *, config: EngineConfig | None = None
    ) -> tuple[str, AsyncEngine]:
        """Drop `model_id` if resident, then load it again.

        The way a changed `ctx_override` is made to take effect. Unload and
        load are one critical section so a request arriving mid-swap cannot
        acquire the engine that is on its way out.

        `config` loads at an explicit geometry INSTEAD of the pool's config
        and the persisted override. That is how a probe gets an engine at a
        trial size without the trial being written to disk as if it were a
        setting -- the override file only ever holds a value someone chose.
        """
        mid = self.resolve(model_id)
        entry = self._entries[mid]
        async with self._lock:
            await self._unload_locked(mid, reason="reload")
            await self._make_room(entry)
            rec = await self._load(entry, config=config)
            self._loaded.move_to_end(mid)
            self._clock += 1.0
            entry.last_used = self._clock
            return mid, rec.engine

    def engine_for(self, model_id: str) -> Any | None:
        """The raw engine if resident, else None. Read-only callers (stats,
        /health) use this so they never trigger a load."""
        rec = self._loaded.get(model_id)
        return rec.raw if rec is not None else None

    def resolve(self, model_id: str | None) -> str:
        """Map a request's `model` onto a known id.

        A single known model answers to any name, which keeps clients that
        hardcode "local" or "gpt-3.5-turbo" working -- the same latitude the
        single-model server had. With several models the name must match.
        """
        if model_id and model_id in self._entries:
            return model_id
        if len(self._entries) == 1:
            return next(iter(self._entries))
        if not self._entries:
            raise ModelPoolError(f"no models found under {self.model_dir}")
        raise ModelPoolError(
            f"unknown model {model_id!r}; available: {', '.join(sorted(self._entries))}"
        )

    # -- residency ---------------------------------------------------------

    async def acquire(self, model_id: str | None) -> tuple[str, AsyncEngine]:
        """Resolve, load if needed, and mark most-recently-used."""
        mid = self.resolve(model_id)
        entry = self._entries[mid]
        if self._maintenance is not None:
            # Checked outside the lock on purpose: the maintainer holds the
            # lock for whole loads, and a request should hear "busy" now
            # rather than after minutes of waiting for it.
            raise ModelPoolBusy(f"model pool is busy: {self._maintenance}")
        async with self._lock:
            rec = self._loaded.get(mid)
            if rec is None:
                if not entry.path.exists():
                    # Checked before making room, not only in `_load`: a
                    # model that cannot load must not evict a resident one.
                    raise ModelPoolError(
                        f"{mid} is no longer on disk at {entry.path}; "
                        "rescan the model directory"
                    )
                await self._make_room(entry)
                rec = await self._load(entry)
            self._loaded.move_to_end(mid)
            self._clock += 1.0
            entry.last_used = self._clock
            return mid, rec.engine

    def request_started(self, model_id: str) -> None:
        rec = self._loaded.get(model_id)
        if rec is not None:
            rec.in_flight += 1
            rec.drained.clear()

    def request_finished(self, model_id: str) -> None:
        rec = self._loaded.get(model_id)
        if rec is None:
            return
        rec.in_flight = max(0, rec.in_flight - 1)
        if rec.in_flight == 0:
            rec.drained.set()

    async def _make_room(self, incoming: ModelEntry) -> None:
        need = int(incoming.size_bytes * _LOAD_OVERHEAD)
        if self.budget_bytes and need > self.budget_bytes:
            raise ModelPoolError(
                f"{incoming.model_id} needs ~{need // 1024**3} GiB but the pool budget "
                f"is {self.budget_bytes // 1024**3} GiB; it cannot be served on this host"
            )
        # `budget_bytes == 0` means the RAM size was unreadable, not "no room".
        # The guard above already reads it that way (it skips on falsy); this
        # loop used to read the same 0 as a hard cap and evict EVERY resident
        # model before each load, so a host where `sysctl` is off PATH -- a
        # GUI app does not inherit a login shell's -- silently degraded to a
        # one-model pool that reloaded 17 GiB on every switch.
        while (
            self.budget_bytes
            and self._loaded
            and self.resident_bytes + need > self.budget_bytes
        ):
            victim_id = next(iter(self._loaded))  # LRU end
            await self._unload_locked(victim_id, reason="evicted for " + incoming.model_id)

    async def _load(
        self, entry: ModelEntry, *, config: EngineConfig | None = None
    ) -> _Loaded:
        if not entry.path.exists():
            # The directory can go between two scans (a delete from the
            # admin UI, or by hand). Refuse here, as an admission error the
            # routes answer 400 to, rather than handing a missing path to the
            # engine constructor -- which for MLX falls through to the hub
            # loader and raises something no surface maps.
            raise ModelPoolError(
                f"{entry.model_id} is no longer on disk at {entry.path}; "
                "rescan the model directory"
            )
        logger.info("pool: loading %s (%s)", entry.model_id, entry.kind)
        if config is None:
            config = self.config
            override = self._ctx_overrides.get(entry.model_id)
            if override:
                config = dataclasses.replace(config, n_ctx=override)
                logger.info(
                    "pool: %s loading with measured n_ctx=%d", entry.model_id, override
                )
            elif config.n_ctx_auto and (auto := default_ctx(entry)) != config.n_ctx:
                config = dataclasses.replace(config, n_ctx=auto)
                logger.info("pool: %s loading with a default n_ctx=%d", entry.model_id, auto)
        else:
            logger.info(
                "pool: %s loading at an explicit n_ctx=%d", entry.model_id, config.n_ctx
            )
        raw = await asyncio.to_thread(self._factory, entry, config)
        engine = AsyncEngine(raw)
        await engine.start()
        rec = _Loaded(engine=engine, raw=raw, entry=entry)
        self._loaded[entry.model_id] = rec
        entry.loaded = True
        return rec

    async def unload(self, model_id: str) -> bool:
        async with self._lock:
            return await self._unload_locked(model_id, reason="requested")

    async def _unload_locked(self, model_id: str, *, reason: str) -> bool:
        rec = self._loaded.get(model_id)
        if rec is None:
            return False
        if rec.in_flight:
            # Never kill live requests: wait for the stream to finish. The
            # alternative (dropping them) turns an eviction into a 500 for
            # whoever happened to be mid-generation.
            logger.info(
                "pool: %s has %d in flight, draining before unload",
                model_id, rec.in_flight,
            )
            await rec.drained.wait()
        logger.info("pool: unloading %s (%s)", model_id, reason)
        await rec.engine.stop()
        self._loaded.pop(model_id, None)
        rec.entry.loaded = False
        return True

    async def unload_all(self, *, reason: str = "requested") -> list[str]:
        """Unload everything under ONE hold of the lock; the ids dropped.

        One critical section, not one `unload` per id: a load in flight
        holds the lock, so this waits for it to land and then drops it too,
        where a per-id loop would have listed the residents before the load
        finished and left the new engine behind.
        """
        async with self._lock:
            dropped: list[str] = []
            for mid in list(self._loaded):
                if await self._unload_locked(mid, reason=reason):
                    dropped.append(mid)
            return dropped

    async def stop_all(self) -> None:
        await self.unload_all(reason="shutdown")


def safety_gap(path: str | Path, kind: str) -> str | None:
    """Why `--safety on` cannot monitor this model, or None if it can.

    A pool serves whatever is in the directory, and probes exist for few architectures, so
    "on" means "monitor the models that have probes": the others load unmonitored and are
    reported as such, which a single-model server refuses to do.
    """
    if kind != "mlx":
        return "GGUF models run on the Metal engine, which Safety cannot read"
    try:
        from ..safety.config import bundled_plan
    except ImportError:
        return "the safety extra is not installed"
    try:
        model_type = json.loads((Path(path) / "config.json").read_text()).get("model_type", "")
    except (OSError, ValueError):
        return "its config.json could not be read"
    try:
        bundled_plan(model_type)
    except ValueError:
        return f"no probes are bundled for {model_type or 'this kind of'} models"
    return None


def _build_engine(entry: ModelEntry, config: EngineConfig) -> Any:
    """Construct the backend engine for one entry. Runs off the event loop."""
    if config.safety_config and safety_gap(entry.path, entry.kind):
        config = dataclasses.replace(config, safety_config=None)
    if entry.kind == "mlx":
        from .mlx_engine import MLXEngine

        cfg = _with_engine(config, "mlx")
        return MLXEngine(str(entry.path), cfg)
    from .._br_metal import Model
    from .metal_engine import MetalEngine

    cfg = _with_engine(config, "metal")
    model = Model(str(entry.path))
    return MetalEngine(model, cfg)


def native_ctx_of(engine: Any) -> int | None:
    """The trained context length a RESIDENT engine exposes, or None.

    MetalEngine carries a llama.cpp `Model` with `n_ctx_train`; MLXEngine
    does not surface the config value, so it answers None here rather than
    reporting the serving window as if it were the model's own. Shared by
    the pool and the single-model models list so the two cannot read the
    number differently.
    """
    model = getattr(engine, "model", None)
    value = getattr(model, "n_ctx_train", None)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


#: The context an MLX model gets when nobody chose one. An MLX context is a limit, not
#: an allocation (the KV cache grows with the prompt), so the old 4096 bought nothing
#: and refused any prompt a coding agent sends. Larger is the Context benchmark's to
#: find: it measures what the machine holds and stores it per model.
DEFAULT_MLX_CTX = 32768


def default_ctx(entry: ModelEntry, fallback: int = 4096) -> int:
    """The context to load `entry` with when none was asked for or measured."""
    if entry.kind != "mlx":
        return fallback  # Metal allocates its KV cache for the whole context up front
    native = _native_ctx_from_config(entry.path)
    return min(native, DEFAULT_MLX_CTX) if native else DEFAULT_MLX_CTX


def _native_ctx_from_config(path: Path) -> int | None:
    """`max_position_embeddings` from an MLX model's `config.json`.

    Anything unreadable, absent or non-positive answers None. A model whose
    own context length we cannot establish must not be described as having
    one -- the caller reports "unknown", which is true, instead of a default
    that would silently cap or uncap a search.
    """
    try:
        with (path / _MLX_MARKER).open("r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception:  # noqa: BLE001 - absent or malformed config: unknown, not fatal
        return None
    # Multimodal checkpoints (Qwen4) keep the text model's settings one level down.
    for section in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}):
        for key in ("max_position_embeddings", "max_sequence_length", "n_positions"):
            value = section.get(key)
            if isinstance(value, int) and value > 0:
                return value
    return None


def _read_ctx_overrides(model_dir: Path) -> dict[str, int]:
    """Per-model `n_ctx` overrides from the model directory.

    Every failure mode -- no file, bad JSON, a value that is not a positive
    int -- degrades to "no override for that model". A corrupt settings file
    must not stop the pool serving; the cost of ignoring it is one model
    loading at the default context, which is what happened before the file
    existed.
    """
    path = model_dir / _CTX_FILE
    if not path.exists():
        path = model_dir / _LEGACY_CTX_FILE
    try:
        with path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except Exception:  # noqa: BLE001 - see above
        return {}
    if not isinstance(raw, dict):
        return {}
    table = raw.get("n_ctx")
    if not isinstance(table, dict):
        return {}
    out: dict[str, int] = {}
    for mid, value in table.items():
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            out[str(mid)] = value
    return out


def _write_ctx_overrides(model_dir: Path, overrides: dict[str, int]) -> None:
    """Replace the override file atomically.

    Written to a temporary file in the same directory and renamed, so a
    reader never sees a half-written file and a crash mid-write leaves the
    previous settings intact rather than an empty one.
    """
    try:
        model_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(model_dir), prefix=".bigrabbit-context-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"n_ctx": overrides}, fh, indent=2, sort_keys=True)
            os.replace(tmp, model_dir / _CTX_FILE)
        except Exception:  # noqa: BLE001 - not a swallow: this removes the
            # half-written temporary file and re-raises, so the caller below
            # still sees why the write failed.
            os.unlink(tmp)
            raise
    except Exception as exc:  # noqa: BLE001 - a read-only model dir must not
        # fail the caller: the in-process override is already set and correct.
        logger.warning("pool: could not persist context overrides: %s", exc)


def _with_engine(config: EngineConfig, kind: str) -> EngineConfig:
    """A copy of `config` pinned to one backend.

    The pool can hold MLX and Metal models at once, so a single config's
    `engine` field cannot describe all of them; each load gets its own.
    """
    import dataclasses

    return dataclasses.replace(config, engine=kind)
