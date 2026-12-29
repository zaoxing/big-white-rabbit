# Ported from BigRabbit (python/bigrabbit/safety/extensions.py, Apache-2.0); see NOTICE.
"""Resolve user-provided probe and policy classes from the safety plan."""
from importlib import import_module


def extension(path, base, kind):
    module, _, name = path.partition(":")
    if not module or not name:
        raise ValueError(f"unknown {kind} {path!r}")
    try:
        cls = getattr(import_module(module), name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f"cannot load {kind} {path!r}: {exc}") from exc
    if not isinstance(cls, type) or not issubclass(cls, base):
        raise ValueError(f"{path} must implement bigrabbit.safety.{base.__name__}")
    return cls
