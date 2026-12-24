# From BigRabbit (python/bigrabbit/safety/probes.py, Apache-2.0); see NOTICE.
from __future__ import annotations

import numpy as np

# Scopes whose rows lie in the prompt, and so must survive a prefix-cache hit.
PREFIX_SCOPES = {"all", "prompt", "tool"}


def sigmoid(logit: float) -> float:
    return float(np.exp(-np.logaddexp(0, -logit)))
