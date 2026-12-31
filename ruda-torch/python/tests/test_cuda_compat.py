"""Host-executable and device-agnostic contract tests for ``ruda_torch.cuda_compat``."""

from __future__ import annotations

import importlib
import io
import os
from pathlib import Path
import sys
import types

import pytest
import torch
from torch import nn

NAME = "ruda_cuda_compat_host_test"
package = types.ModuleType(NAME)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "ruda_torch")]
package.is_available = lambda: True
package.is_initialized = lambda: True
package._lazy_init = lambda: None
package._is_in_bad_fork = lambda: False
package.device_count = lambda: 1
package.current_device = lambda: 0
package.get_device_name = lambda device=None: "RUDA Test GPU"
package.get_device_capability = lambda device=None: (8, 9)
package.is_bf16_supported = lambda including_emulation=False: True
package.get_amp_supported_dtype = lambda: [torch.float16, torch.bfloat16]
package.synchronize = lambda device=None: None
package.empty_cache = lambda: 0
sys.modules[NAME] = package

cuda_compat = importlib.import_module(NAME + ".cuda_compat")


@pytest.fixture(autouse=True)
def clean_cuda_compat():
    cuda_compat.restore_cuda()
    yield
    cuda_compat.restore_cuda()


def test_remap_cuda_device_preserves_non_cuda_and_maps_cuda_variants():
    orig_device = cuda_compat._ORIG_TORCH_DEVICE
    with cuda_compat.cuda_compat(_target_device_type="meta", patch_distributed=False):
        assert cuda_compat.remap_cuda_device(None) is None
        assert cuda_compat.remap_cuda_device("cpu") == "cpu"
        assert cuda_compat.remap_cuda_device("cuda") == orig_device("meta")
        assert cuda_compat.remap_cuda_device("cuda:0") == orig_device("meta", 0)
        assert cuda_compat.remap_cuda_device(orig_device("cuda", 2)) == orig_device("meta", 2)
        assert cuda_compat.remap_cuda_device(0, allow_int=False) == 0
        assert cuda_compat.remap_cuda_device(0, allow_int=True) == orig_device("meta", 0)


def test_torch_device_and_generator_proxies_preserve_isinstance():
    with cuda_compat.cuda_compat(_target_device_type="cpu", patch_distributed=False):
        d0 = torch.device("cuda")
        d1 = torch.device("cuda:0")
        d2 = torch.device("cuda", 0)
        d3 = torch.device(0)
        assert d0.type == "cpu"
        assert d1 == cuda_compat._ORIG_TORCH_DEVICE("cpu", 0)
        assert d2 == cuda_compat._ORIG_TORCH_DEVICE("cpu", 0)
        assert d3 == cuda_compat._ORIG_TORCH_DEVICE("cpu", 0)
        assert isinstance(d0, torch.device)
        assert isinstance(d1, torch.device)

        gen = torch.Generator("cuda")
        assert gen.device.type == "cpu"
        assert isinstance(gen, torch.Generator)


def test_tensor_module_and_factories_redirect_hardcoded_cuda_calls():
    class HardcodedCudaModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # Mirrors Unlimited-OCR's `inputs_embeds.masked_scatter_(mask.cuda(), ...)`
            # and hardcoded factory `device="cuda"` calls.
            bias = torch.ones((4,), device="cuda", dtype=x.dtype)
            y = self.linear(x.cuda()) + bias
            src = torch.full_like(y, 2.0, device="cuda:0")
            return y.masked_scatter(mask.unsqueeze(-1).cuda(), src)

    with cuda_compat.cuda_compat(_target_device_type="cpu", patch_distributed=False):
        mod = HardcodedCudaModule().cuda()
        assert next(mod.parameters()).device.type == "cpu"
        x = torch.arange(8, dtype=torch.float32, device="cuda").reshape(2, 4)
        mask = torch.tensor([[True], [False]], device="cuda:0").expand(2, 1)
        out = mod(x, mask.squeeze(-1))
        assert out.device.type == "cpu"
        assert out.shape == (2, 4)

        legacy = x.type("torch.cuda.HalfTensor")
        assert legacy.device.type == "cpu"
        assert legacy.dtype == torch.float16


def test_autocast_and_torch_cuda_queries_redirect_and_restore_cleanly():
    orig_is_available = torch.cuda.is_available
    orig_tensor_cuda = torch.Tensor.cuda
    orig_device_cls = torch.device

    with cuda_compat.cuda_compat(_target_device_type="cpu", patch_distributed=False):
        assert cuda_compat.is_cuda_compat_enabled()
        assert torch.cuda.is_available() is True
        assert torch.cuda.device_count() == 1
        assert torch.cuda.current_device() == 0
        assert torch.cuda.get_device_name(0) == "RUDA Test GPU"
        assert torch.cuda.get_device_capability("cuda:0") == (8, 9)
        assert "sm_89" in torch.cuda.get_arch_list()
        torch.cuda.synchronize("cuda:0")
        assert torch.cuda.empty_cache() == 0

        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert torch.is_autocast_enabled("cuda") is True
            assert torch.get_autocast_dtype("cuda") == torch.bfloat16

        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            assert torch.is_autocast_enabled("cuda") is True

        with cuda_compat.suspend_cuda_compat():
            raw_dev = torch.device("cuda", 0)
            assert raw_dev.type == "cuda"

    assert not cuda_compat.is_cuda_compat_enabled()
    assert torch.cuda.is_available is orig_is_available
    assert torch.Tensor.cuda is orig_tensor_cuda
    assert torch.device is orig_device_cls


def test_torch_load_map_location_and_optional_triton_is_cuda_flags():
    buf = io.BytesIO()
    torch.save({"w": torch.tensor([1.0, 2.0])}, buf)

    prev_backend = os.environ.get("TRITON_DEFAULT_BACKEND")
    prev_device = os.environ.get("RUDA_TRITON_DEVICE")

    with cuda_compat.cuda_compat(
        _target_device_type="cpu",
        enable_triton=True,
        patch_distributed=False,
    ):
        assert os.environ.get("TRITON_DEFAULT_BACKEND") == "ruda"
        assert os.environ.get("RUDA_TRITON_DEVICE") == "cpu"
        t = torch.zeros(2, device="cuda")
        assert t.is_cuda is True

        buf.seek(0)
        loaded = torch.load(buf, map_location="cuda:0", weights_only=True)
        assert loaded["w"].device.type == "cpu"

        buf.seek(0)
        loaded_dict = torch.load(
            buf, map_location={"cpu": "cuda:0"}, weights_only=True
        )
        assert loaded_dict["w"].device.type == "cpu"

    assert os.environ.get("TRITON_DEFAULT_BACKEND") == prev_backend
    assert os.environ.get("RUDA_TRITON_DEVICE") == prev_device


def test_transformers_flash_attn_probe_disabled_during_compat():
    fake_utils = types.ModuleType("transformers.utils")
    fake_utils.is_flash_attn_2_available = lambda: True
    fake_utils.is_xformers_available = lambda: True
    saved_mod = sys.modules.get("transformers.utils")
    sys.modules["transformers.utils"] = fake_utils
    try:
        with cuda_compat.cuda_compat(
            _target_device_type="cpu",
            patch_distributed=False,
            disable_cuda_extensions=True,
        ):
            assert fake_utils.is_flash_attn_2_available() is False
            assert fake_utils.is_xformers_available() is False
        assert fake_utils.is_flash_attn_2_available() is True
        assert fake_utils.is_xformers_available() is True
    finally:
        if saved_mod is None:
            sys.modules.pop("transformers.utils", None)
        else:
            sys.modules["transformers.utils"] = saved_mod


def test_pre_ampere_bf16_coercion_maps_to_fp16_cleanly():
    with cuda_compat.cuda_compat(
        _target_device_type="cpu",
        patch_distributed=False,
        coerce_bf16_on_pre_ampere=True,
    ):
        z = torch.zeros((2, 3), dtype=torch.bfloat16, device="cuda")
        assert z.dtype == torch.float16
        c = torch.ones((2, 3)).to(torch.bfloat16)
        assert c.dtype == torch.float16
        b = torch.ones((2, 3)).bfloat16()
        assert b.dtype == torch.float16
        lin = nn.Linear(3, 3, dtype=torch.bfloat16).cuda()
        assert lin.weight.dtype == torch.float16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            assert torch.get_autocast_dtype("cuda") == torch.float16
