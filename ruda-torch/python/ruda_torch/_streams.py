"""RUDA execution streams/events. No host wait is hidden in query or wait_event.

The underlying C++ DeviceGuard also supports torch.Stream/torch.Event. These
wrappers provide torch.ruda's context-manager conveniences on the same IDs.
"""
from contextlib import contextmanager
import struct
import torch
from . import _C
from .device_api import (
    device_context,
    get_current_device,
    normalize_device_index,
    query_device_count,
)


def _device(value):
    return normalize_device_index(value, allow_none=True, count=query_device_count(_C), c_ext=_C)


@contextmanager
def _on_device(index: int):
    count = query_device_count(_C)
    if index == get_current_device(count=count, c_ext=_C):
        yield
    else:
        with device_context(index, count=count, c_ext=_C):
            yield


class Stream:
    def __init__(self, device=None, *, priority=0, _id=None):
        if not isinstance(priority, int) or not -(1 << 31) <= priority < (1 << 31):
            raise ValueError("priority must be a signed 32-bit integer")
        idx = _device(device)
        self.device = torch.device("ruda", idx)
        with _on_device(idx):
            if priority != 0 and _id is None:
                # Old native op 1 ignored flags. Negotiate with the additive range
                # command first so an old library cannot silently create priority 0.
                _C.stream_command(15)
            self.stream_id = _C.stream_command(1, 0, 0, priority & 0xffffffff) if _id is None else int(_id)

    @property
    def priority(self):
        with _on_device(self.device.index):
            bits = _C.stream_command(14, self.stream_id)
        return bits - (1 << 32) if bits & (1 << 31) else bits

    def query(self):
        with _on_device(self.device.index):
            return bool(_C.stream_command(3, self.stream_id))

    def synchronize(self):
        with _on_device(self.device.index):
            _C.stream_command(4, self.stream_id)

    def wait_event(self, event):
        with _on_device(self.device.index):
            _C.stream_command(6, self.stream_id, event._id)

    def wait_stream(self, other):
        event = Event()
        event.record(other)
        self.wait_event(event)

    def record_event(self, event=None):
        event = Event() if event is None else event
        event.record(self)
        return event


class Event:
    def __init__(self, *, enable_timing=False):
        self._id = 0
        self._timing = bool(enable_timing)
        self._device_index = None

    def record(self, value=None):
        value = current_stream() if value is None else value
        idx = value.device.index
        with _on_device(idx):
            self._id = _C.stream_command(5, value.stream_id, self._id, int(self._timing))
            self._device_index = idx
        return self

    def wait(self, value=None):
        (current_stream() if value is None else value).wait_event(self)

    def query(self):
        idx = _device(self._device_index)
        with _on_device(idx):
            return bool(_C.stream_command(7, 0, self._id))

    def synchronize(self):
        idx = _device(self._device_index)
        with _on_device(idx):
            _C.stream_command(8, 0, self._id)

    def elapsed_time(self, other):
        if not self._timing or not other._timing:
            raise ValueError("elapsed_time requires timing-enabled events")
        idx = _device(self._device_index)
        with _on_device(idx):
            bits = _C.stream_command(10, self._id, other._id)
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    def close(self):
        if self._id:
            idx = _device(self._device_index)
            with _on_device(idx):
                _C.stream_command(9, 0, self._id)
            self._id = 0

    def __del__(self):
        # Keep finalizers non-throwing, but do not silence runtime errors from
        # explicit close(), record(), query(), wait() or synchronize().
        try:
            self.close()
        except Exception:
            pass


def current_stream(device=None):
    idx = _device(device)
    with _on_device(idx):
        return Stream(device=idx, _id=_C.stream_command(0))


def default_stream(device=None):
    idx = _device(device)
    return Stream(device=idx, _id=0)


def get_stream_priority_range(device=None):
    idx = _device(device)
    with _on_device(idx):
        bits = _C.stream_command(15)
    def signed(value):
        return value - (1 << 32) if value & (1 << 31) else value
    return signed(bits & 0xffffffff), signed(bits >> 32)


@contextmanager
def stream(value):
    if not isinstance(value, Stream):
        raise TypeError("expected a RUDA Stream")
    with _on_device(value.device.index):
        previous = _C.stream_command(2, value.stream_id)
        try:
            yield value
        finally:
            _C.stream_command(2, previous)


def record_stream(tensor, value):
    """Keep allocation alive until already submitted work on value completes."""
    if not isinstance(value, Stream):
        raise TypeError("expected a RUDA Stream")
    _C.record_stream(tensor, value.stream_id)
