"""Thread-local higher-order autograd policy for fused RUDA primitives."""
from __future__ import annotations

from contextlib import contextmanager
import os
import threading

__all__ = [
    "higher_order_autograd",
    "is_higher_order_autograd_enabled",
    "set_higher_order_autograd",
]

_tls = threading.local()


def _default_env() -> bool:
    return os.environ.get("RUDA_TORCH_HIGHER_ORDER_AUTOGRAD", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def is_higher_order_autograd_enabled() -> bool:
    """Return ``True`` when fused RUDA primitives build differentiable backward graphs."""
    val = getattr(_tls, "enabled", None)
    return _default_env() if val is None else bool(val)


def set_higher_order_autograd(enabled: bool) -> None:
    """Enable or disable higher-order autograd (``create_graph=True``) on fused RUDA ops."""
    if type(enabled) is not bool:
        raise TypeError("enabled must be a bool")
    _tls.enabled = enabled


@contextmanager
def higher_order_autograd(enabled: bool = True):
    """Context manager enabling 2nd/Nth-order derivatives on fused RUDA primitives."""
    prev = getattr(_tls, "enabled", None)
    set_higher_order_autograd(enabled)
    try:
        yield
    finally:
        if prev is None:
            delattr(_tls, "enabled")
        else:
            _tls.enabled = prev
