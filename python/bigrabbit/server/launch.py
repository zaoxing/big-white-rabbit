"""`br serve` -- load a model, build the app, run uvicorn.

Replaces BigRabbit for Mac's ``server/launch.py``, which spawns scheduler/tokenizer/detokenizer
processes and wires them over ZMQ. There is nothing to spawn here: one process owns the
model, and the engine thread is started by the app's lifespan hook.
"""

from __future__ import annotations

import logging

from .._br_metal import Model, ModelParams
from ..engine.config import EngineConfig


def _configure_br_logging(log_level: str) -> None:
    """Give br's own loggers a handler, at uvicorn's level.

    uvicorn configures only its own logger namespace, and the root logger it
    leaves alone has no handler -- so everything br logs below WARNING goes
    nowhere and `logging.lastResort` swallows it. The preload message was
    invisible in the packaged app's server.log for exactly that reason, which
    is the one place a user would look to find out whether the model warmed.

    Scoped to the "bigrabbit" logger rather than configuring the root, so enabling
    it does not also turn on INFO chatter from transformers, httpx and mlx.
    """
    br_logger = logging.getLogger("bigrabbit")
    br_logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    if not br_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(message)s"))
        br_logger.addHandler(handler)
        # uvicorn's own records already reach stderr; propagating would print
        # every br line a second time once the root logger gains a handler.
        br_logger.propagate = False


def serve(
    model_path: str,
    *,
    host: str = "127.0.0.1",
    port: int = 1919,
    n_gpu_layers: int = -1,
    n_ctx: int = 4096,
    n_ctx_auto: bool = False,
    n_batch: int = 512,
    n_ubatch: int | None = None,
    n_seq_max: int = 8,
    n_threads: int = 0,
    n_threads_batch: int = 0,
    flash_attn: bool = True,
    kv_unified: bool = False,
    kv_type: str = "f16",
    served_model_name: str | None = None,
    log_level: str = "info",
    draft_model_path: str | None = None,
    speculative: bool = False,
    spec_max_drafts: int = 4,
    mlx_prefix_cache: bool = False,
    mlx_prefix_cache_size: int = 2,
    mlx_kv_bits: int | None = None,
    model_dir: str | None = None,
    preload: str | None = None,
    mlx_batch: bool = False,
    mlx_concurrency: str = "off",
    mlx_ngram_ssd: bool = False,
    mlx_expert_ssd: int = 0,
    mlx_mtp: bool = False,
    mlx_mtp_depth: int = 0,
    prefix_cache: bool = False,
    prefix_cache_pins: int = 2,
    prefix_cache_min_tokens: int = 256,
    record_experts: bool = False,
    ssd_hotlist: bool = False,
    ssd_hotlist_k: int = 32,
    ssd_hotlist_bytes: int | None = None,
    safety_config: str | None = None,
    engine: str = "metal",
    api_key: str | None = None,
) -> None:
    import uvicorn

    from .app import build_app

    _configure_br_logging(log_level)

    config = EngineConfig(
        n_ctx=n_ctx,
        n_ctx_auto=n_ctx_auto,
        n_batch=n_batch,
        n_ubatch=n_ubatch if n_ubatch is not None else n_batch,
        n_seq_max=n_seq_max,
        n_threads=n_threads,
        n_threads_batch=n_threads_batch,
        flash_attn=flash_attn,
        kv_unified=kv_unified,
        kv_type=kv_type,
        speculative=speculative,
        spec_max_drafts=spec_max_drafts,
        mlx_prefix_cache=mlx_prefix_cache,
        mlx_prefix_cache_size=mlx_prefix_cache_size,
        mlx_kv_bits=mlx_kv_bits,
        mlx_batch=mlx_batch,
        mlx_concurrency=mlx_concurrency,
        mlx_ngram_ssd=mlx_ngram_ssd,
        mlx_expert_ssd=mlx_expert_ssd,
        mlx_mtp=mlx_mtp,
        mlx_mtp_depth=mlx_mtp_depth,
        prefix_cache=prefix_cache,
        prefix_cache_pins=prefix_cache_pins,
        prefix_cache_min_tokens=prefix_cache_min_tokens,
        record_experts=record_experts,
        ssd_hotlist=ssd_hotlist,
        ssd_hotlist_k=ssd_hotlist_k,
        ssd_hotlist_bytes=ssd_hotlist_bytes,
        safety_config=safety_config,
        engine=engine,
    )
    if model_dir is not None:
        # Pool mode: nothing is loaded until a request names a model, so this
        # returns immediately even for a directory of 27B weights.
        app = build_app(
            None, config, served_model_name=served_model_name, model_dir=model_dir,
            preload=preload, api_key=api_key,
        )
        uvicorn.run(app, host=host, port=port, log_level=log_level, workers=1)
        return

    if engine == "mlx":
        # model_path names an MLX weights directory here, not a GGUF: no
        # llama Model to load (MLXEngine loads it lazily itself).
        app = build_app(
            None, config,
            served_model_name=served_model_name, mlx_model_path=model_path, api_key=api_key,
        )
        uvicorn.run(app, host=host, port=port, log_level=log_level, workers=1)
        return

    mp = ModelParams()
    mp.n_gpu_layers = n_gpu_layers
    model = Model(model_path, mp)
    # A second resident model: the drafter's weights live alongside the
    # target's, so budget ~target + draft weights before enabling this.
    draft_model = Model(draft_model_path, mp) if draft_model_path else None

    app = build_app(
        model, config,
        served_model_name=served_model_name, draft_model=draft_model, api_key=api_key,
    )

    try:
        # Single worker on purpose: the model and its KV cache live in this process, so a
        # second worker would load a second copy of the weights and halve the RAM budget.
        uvicorn.run(app, host=host, port=port, log_level=log_level, workers=1)
    finally:
        # Release the weights explicitly. The app's lifespan already closed the context;
        # the model is separate and, held alive by FastAPI's route closures, may outlive
        # Python's last collection -- at which point ggml's Metal device destructor
        # asserts on its non-empty residency sets and abort()s a process that had already
        # shut down cleanly. See docs/llamacpp-notes.md.
        model.close()
        if draft_model is not None:
            draft_model.close()
