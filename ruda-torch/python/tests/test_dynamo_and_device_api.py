"""Host-executable tests for ``dynamo_backend`` (``backend="ruda"``) and ``device_api``."""

import copy
import importlib
from pathlib import Path
import sys
import types

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

if getattr(torch._C, "_get_privateuse1_backend_name", lambda: "")() != "ruda":
    torch.utils.rename_privateuse1_backend("ruda")

NAME = "ruda_dynamo_device_host_test"
package = types.ModuleType(NAME)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "ruda_torch")]
package._graph_available = False
sys.modules[NAME] = package

dynamo_backend = importlib.import_module(NAME + ".dynamo_backend")
device_api = importlib.import_module(NAME + ".device_api")


@pytest.fixture(autouse=True)
def isolated_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def test_named_ruda_backend_registers_and_compiles_forward_backward():
    dynamo_backend.register_dynamo_backend("ruda", force=True)
    assert dynamo_backend.is_dynamo_backend_registered("ruda")

    class LlamaStyleBlock(torch.nn.Module):
        def __init__(self, hidden: int = 16):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden))
            self.proj = torch.nn.Linear(hidden, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_dtype = x.dtype
            xf = x.to(torch.float32)
            var = xf.pow(2).mean(-1, keepdim=True)
            normed = (xf * torch.rsqrt(var + 1e-5)).to(orig_dtype) * self.weight
            return self.proj(normed.contiguous())

    torch.manual_seed(7)
    model = LlamaStyleBlock(16)
    ref_model = copy.deepcopy(model)
    compiled = torch.compile(
        model,
        backend="ruda",
        options={"device_type": "cpu", "native": "off"},
    )

    x = torch.randn(4, 16, requires_grad=True)
    rx = x.detach().clone().requires_grad_(True)
    out = compiled(x)
    ref = ref_model(rx)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)

    out.square().mean().backward()
    ref.square().mean().backward()
    torch.testing.assert_close(x.grad, rx.grad, rtol=1e-4, atol=1e-5)
    for p, rp in zip(model.parameters(), ref_model.parameters()):
        torch.testing.assert_close(p.grad, rp.grad, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_optimize_fx_graph_fuses_weighted_rms_norm_and_drops_noop_contiguous(dtype):
    if not hasattr(torch.nn.functional, "rms_norm"):
        pytest.skip("torch.nn.functional.rms_norm requires PyTorch >= 2.4")

    def fn(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        y = x.contiguous()
        xf = y.to(torch.float32)
        normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5)).to(dtype) * w
        return normed + 1.0

    x = torch.randn(3, 32, dtype=dtype)
    w = torch.randn(32, dtype=dtype)
    gm = make_fx(fn)(x, w)
    expected = gm(x, w)
    optimized = dynamo_backend.optimize_fx_graph(gm)

    targets = [n.target for n in optimized.graph.nodes if n.op == "call_function"]
    assert torch.nn.functional.rms_norm in targets
    assert torch.ops.aten.contiguous.default not in targets
    actual = optimized(x, w)
    tol = 2e-2 if dtype != torch.float32 else 2e-6
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)


def test_device_api_index_validation_contexts_and_memory_stats():
    assert device_api.normalize_device_index(None, count=2) == 0
    assert device_api.normalize_device_index(1, count=2) == 1
    assert device_api.normalize_device_index("ruda:1", count=2) == 1
    with pytest.raises(ValueError):
        device_api.normalize_device_index(1, count=1)
    with pytest.raises(ValueError):
        device_api.normalize_device_index("cpu", count=1)

    with device_api.device_context(1, count=2):
        assert device_api.get_current_device(count=2) == 1
    assert device_api.get_current_device(count=2) == 0

    props = device_api.get_device_properties_for(0)
    assert isinstance(props.name, str) and props.name
    assert props.major >= 1 and props.warp_size > 0

    device_api.reset_peak_stats()
    stats = device_api.compute_memory_stats(
        lambda: {"addmm_workspace_bytes_total": 4096, "paged_workspace_bytes_total": 2048}
    )
    assert stats["workspace_bytes.cumulative"] == 6144
    assert stats["workspace_bytes.peak_observed"] == 6144
    device_api.reset_peak_stats()
    stats_after = device_api.compute_memory_stats(lambda: {})
    assert stats_after["workspace_bytes.peak_observed"] == 0


def test_multi_device_c_ext_ledger_and_exchange():
    class FakeCExt:
        def __init__(self):
            self.active = 0
            self.ordinals = [2, 5]
            self.ledgers = {
                0: [1048576, 2097152, 8388608, 8388608, 12, 5, 4194304],
                1: [524288, 524288, 4194304, 8388608, 4, 2, 3670016],
            }

        def device_count(self):
            return 2

        def current_device(self):
            return self.active

        def set_device(self, index):
            self.active = int(index)

        def exchange_device(self, index):
            prev = self.active
            self.active = int(index)
            return prev

        def physical_cuda_ordinal(self, index):
            return self.ordinals[int(index)]

        def memory_stat(self, device, kind):
            return self.ledgers[int(device)][int(kind)]

        def reset_peak_memory_stats(self, device=-1):
            targets = [0, 1] if device < 0 else [int(device)]
            for idx in targets:
                row = self.ledgers[idx]
                row[1] = row[0]
                row[3] = row[2]

    c_ext = FakeCExt()
    assert device_api.query_device_count(c_ext) == 2
    assert device_api.physical_cuda_ordinal_for(0, c_ext=c_ext) == 2
    assert device_api.physical_cuda_ordinal_for(1, c_ext=c_ext) == 5
    assert device_api.is_valid_ruda_tensor_device(torch.device("ruda:1"), c_ext)
    assert not device_api.is_valid_ruda_tensor_device(torch.device("ruda:2"), c_ext)

    with device_api.device_context("ruda:1", count=2, c_ext=c_ext):
        assert device_api.get_current_device(count=2, c_ext=c_ext) == 1
        assert c_ext.active == 1
    assert device_api.get_current_device(count=2, c_ext=c_ext) == 0
    assert c_ext.active == 0

    s0 = device_api.compute_memory_stats(lambda: {}, c_ext=c_ext, device=0)
    assert s0["allocated_bytes.all.current"] == 1048576
    assert s0["allocated_bytes.all.peak"] == 2097152
    assert s0["reserved_bytes.all.current"] == 8388608
    assert s0["allocation.all.calls"] == 12
    assert s0["cache.all.hits"] == 5
    assert s0["inactive_split_bytes.all.current"] == 4194304

    device_api.reset_peak_stats(c_ext, device=0)
    s0_reset = device_api.compute_memory_stats(lambda: {}, c_ext=c_ext, device=0)
    s1_untouched = device_api.compute_memory_stats(lambda: {}, c_ext=c_ext, device=1)
    assert s0_reset["allocated_bytes.all.peak"] == 1048576
    assert s1_untouched["reserved_bytes.all.peak"] == 8388608


def test_ruccl_runtime_resolves_pure_ruda_without_torch_cuda(monkeypatch):
    ruccl_runtime = importlib.import_module(NAME + "._ruccl_runtime")

    events = []

    class FakeStream:
        def __init__(self, device=0):
            self.device = device

        def record_event(self):
            events.append(("record", self.device))
            return types.SimpleNamespace(synchronize=lambda: events.append(("event_sync", self.device)))

        def synchronize(self):
            events.append(("stream_sync", self.device))

    from contextlib import contextmanager

    @contextmanager
    def fake_device_ctx(idx):
        events.append(("enter_dev", idx))
        try:
            yield
        finally:
            events.append(("exit_dev", idx))

    @contextmanager
    def fake_stream_ctx(s):
        events.append(("enter_stream", s.device))
        try:
            yield s
        finally:
            events.append(("exit_stream", s.device))

    monkeypatch.setattr(package, "device_count", lambda: 2, raising=False)
    monkeypatch.setattr(package, "current_device", lambda: 1, raising=False)
    monkeypatch.setattr(
        package,
        "_normalize_device_index",
        lambda d=None: 1 if d is None else (int(d.index or 1) if isinstance(d, torch.device) else int(d)),
        raising=False,
    )
    monkeypatch.setattr(package, "_physical_cuda_ordinal", lambda idx=None: {0: 3, 1: 7}[int(idx)], raising=False)
    monkeypatch.setattr(package, "Stream", FakeStream, raising=False)
    monkeypatch.setattr(package, "current_stream", lambda idx=1: FakeStream(idx), raising=False)
    monkeypatch.setattr(package, "device", fake_device_ctx, raising=False)
    monkeypatch.setattr(package, "stream", fake_stream_ctx, raising=False)
    monkeypatch.setattr(package, "synchronize", lambda idx=None: events.append(("dev_sync", idx)), raising=False)

    # Forbid torch.cuda initialization completely to prove pure-ruda execution.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: (_ for _ in ()).throw(AssertionError("torch.cuda.current_device must not be called")),
    )

    dev_type, logical, physical = ruccl_runtime.select_default_gpu_runtime(None, package_name=NAME)
    assert (dev_type, logical, physical) == ("ruda", 1, 7)

    s = ruccl_runtime.create_runtime_stream(dev_type, logical, physical, package_name=NAME)
    assert isinstance(s, FakeStream) and s.device == 1
    with ruccl_runtime.runtime_stream_context(dev_type, logical, physical, s, package_name=NAME):
        ruccl_runtime.synchronize_gpu_device(physical, ruda_index=logical, package_name=NAME)
    assert ("enter_dev", 1) in events
    assert ("enter_stream", 1) in events
    assert ("dev_sync", 1) in events
