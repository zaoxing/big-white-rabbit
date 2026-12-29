"""BigRabbit for Mac: edge-native MoE serving on Apple Silicon.

Phase 0 surface: load a GGUF model onto the Metal backend and generate from it.
Phase 1 adds ``bigrabbit.engine``: N requests interleaved through one
``llama_decode`` per step behind a pluggable ``AdmissionPolicy``. The
control-plane layer (``bigrabbit.server``) arrives in Phase 2.
"""

from __future__ import annotations

from ._br_metal import (  # noqa: F401
    Batch,
    Context,
    ContextParams,
    LazyMode,
    LoadMode,
    Model,
    ModelParams,
    SamplerParams,
    backend_init,
)
from .engine import (  # noqa: F401
    AdmissionPolicy,
    DraftEngine,
    EngineConfig,
    ExpertHotlist,
    FCFSPolicy,
    MetalEngine,
    MLXEngine,
    NgramTable,
    RequestParams,
    RequestState,
    SeqIdExhausted,
    StepBudget,
    StepOutput,
    StepPlan,
)
from .generate import generate

__version__ = "1.0.0"

__all__ = [
    "AdmissionPolicy",
    "Batch",
    "Context",
    "ContextParams",
    "DraftEngine",
    "EngineConfig",
    "ExpertHotlist",
    "FCFSPolicy",
    "LazyMode",
    "LoadMode",
    "MLXEngine",
    "MetalEngine",
    "Model",
    "ModelParams",
    "NgramTable",
    "RequestParams",
    "RequestState",
    "SamplerParams",
    "SeqIdExhausted",
    "StepBudget",
    "StepOutput",
    "StepPlan",
    "__version__",
    "backend_init",
    "generate",
]
