"""Minimal compiler device contexts; this does not register an Inductor backend."""
from contextlib import contextmanager

import torch

from .device_api import (
    device_context,
    exchange_current_device,
    get_current_device,
    normalize_device_index,
    query_device_count,
    set_current_device,
)


def _count():
    from . import _C
    return query_device_count(_C)


def _device_index(device):
    from . import _C
    return normalize_device_index(device, allow_none=True, count=query_device_count(_C), c_ext=_C)


def register_device_interface():
    from torch._dynamo.device_interface import DeviceInterface, register_interface_for_device, device_interfaces
    existing = device_interfaces.get('ruda')
    if existing is not None:
        if not getattr(existing, '_ruda_model_compiler', False):
            raise RuntimeError('another compiler interface is already registered for ruda')
        return

    class RudaInterface(DeviceInterface):
        _ruda_model_compiler = True
        # Generic stream/event classes delegate to the existing C++ DeviceGuard.
        Stream = torch.Stream
        Event = torch.Event

        @staticmethod
        @contextmanager
        def device(device):
            from . import _C
            with device_context(device, count=query_device_count(_C), c_ext=_C):
                yield

        @staticmethod
        def current_device():
            from . import _C
            return get_current_device(count=query_device_count(_C), c_ext=_C)

        @staticmethod
        def set_device(device):
            from . import _C
            set_current_device(device, count=query_device_count(_C), c_ext=_C)

        @staticmethod
        def exchange_device(device):
            from . import _C
            return exchange_current_device(device, count=query_device_count(_C), c_ext=_C)

        maybe_exchange_device = exchange_device

        @staticmethod
        def device_count():
            return _count()

        @staticmethod
        def is_available():
            from . import is_available
            return is_available()

        @staticmethod
        def synchronize(device=None):
            _device_index(device)
            from . import synchronize
            synchronize(device)

        @staticmethod
        def is_bf16_supported(including_emulation=False):
            _ = including_emulation
            return True

    register_interface_for_device('ruda', RudaInterface)
    for idx in range(_count()):
        register_interface_for_device(f'ruda:{idx}', RudaInterface)
