"""GPU parity, zero-transfer, fallback, Conv2d im2col Tensor Core, and PackedLinear auto-TC tests."""

from __future__ import annotations

import copy
import os
import unittest
from unittest import mock

import torch
from torch import nn
import torch.nn.functional as F

import ruda_torch


_FB_TEST_DEF_LIB = torch.library.Library("ruda_test_fb", "DEF")
_FB_TEST_DEF_LIB.define("scale_shift(Tensor x) -> Tensor")
_FB_TEST_CPU_LIB = torch.library.Library("ruda_test_fb", "IMPL", "CPU")
_FB_TEST_CPU_LIB.impl("scale_shift", lambda x: x * 2.5 + 1.0)


class DecompAndFastpathGpuTests(unittest.TestCase):
    def setUp(self):
        ruda_torch.set_fallback_mode("error")
        ruda_torch.reset_fallback_stats()

    def tearDown(self):
        ruda_torch.set_fallback_mode("error")

    def test_decomposed_aten_ops_execute_on_gpu_without_host_transfers(self):
        registered = ruda_torch.decomposed_aten_ops()
        init_stats = ruda_torch.fallback_stats()
        self.assertGreater(
            len(registered) + init_stats["synthesized_ops_registered"] + init_stats["prim_ops_registered"],
            0,
        )

        torch.manual_seed(42)
        x_cpu = torch.linspace(-1.5, 1.5, 64, dtype=torch.float32).reshape(4, 16).requires_grad_()
        y_cpu = torch.linspace(0.2, 1.8, 64, dtype=torch.float32).reshape(4, 16).requires_grad_()
        x_gpu = x_cpu.detach().to("ruda:0").requires_grad_()
        y_gpu = y_cpu.detach().to("ruda:0").requires_grad_()

        def composite_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            h1 = F.mish(a) + F.celu(a, alpha=1.2) + F.hardswish(a) + F.hardsigmoid(a)
            h2 = F.softplus(a) + F.elu(a) + F.leaky_relu(a, 0.1) + F.hardtanh(a, -1.0, 1.0)
            sp = torch.sinc(a) + torch.xlogy(b, b) + torch.special.entr(b)
            dist = torch.cdist(h1, h2)
            loss_h = F.huber_loss(h1, b, delta=0.5) + F.smooth_l1_loss(h2, b, beta=0.5)
            gn = F.group_norm(h1.reshape(4, 4, 2, 2), 2)
            return sp.mean() + dist.mean() + loss_h + gn.mean()

        ruda_torch.synchronize()
        before_exec = ruda_torch.execution_stats()
        ruda_torch.reset_fallback_stats()

        loss_gpu = composite_fn(x_gpu, y_gpu)
        loss_gpu.backward()
        ruda_torch.synchronize()

        after_exec = ruda_torch.execution_stats()
        fb_stats = ruda_torch.fallback_stats()

        self.assertEqual(fb_stats["cpu_fallback_calls"], 0)
        self.assertEqual(before_exec["device_to_host_bytes"], after_exec["device_to_host_bytes"])
        # Only 0-D 4-byte Python float scalar constants (at most a few scalars, < 64B vs 256B tensors) may upload.
        self.assertLessEqual(
            after_exec["host_to_device_bytes"] - before_exec["host_to_device_bytes"],
            64,
        )

        loss_cpu = composite_fn(x_cpu, y_cpu)
        loss_cpu.backward()

        torch.testing.assert_close(loss_gpu.cpu(), loss_cpu, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(x_gpu.grad.cpu(), x_cpu.grad, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(y_gpu.grad.cpu(), y_cpu.grad, rtol=2e-4, atol=2e-4)

    def test_synthesized_out_and_inplace_decomposed_ops(self):
        x_cpu = torch.linspace(-2.0, 2.0, 32, dtype=torch.float32)
        x_gpu = x_cpu.to("ruda:0")
        out_gpu = torch.empty_like(x_gpu)
        torch.sinc(x_gpu, out=out_gpu)
        torch.testing.assert_close(out_gpu.cpu(), torch.sinc(x_cpu), rtol=1e-5, atol=1e-5)

        m_cpu = x_cpu.clone()
        m_gpu = x_gpu.clone()
        F.mish(m_cpu, inplace=True)
        F.mish(m_gpu, inplace=True)
        torch.testing.assert_close(m_gpu.cpu(), m_cpu, rtol=1e-5, atol=1e-5)

    def test_configurable_cpu_fallback_and_strict_default(self):
        a_f32_cpu = torch.tensor([0.5, 1.25, 2.5, 3.75], dtype=torch.float32)
        a_f32_gpu = a_f32_cpu.to("ruda:0")
        a_i32_cpu = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        a_i32_gpu = a_i32_cpu.to("ruda:0")

        call_cases = [
            (
                "ruda_test_fb::scale_shift",
                a_f32_cpu,
                a_f32_gpu,
                lambda t: torch.ops.ruda_test_fb.scale_shift.default(t),
            )
        ]
        if hasattr(torch.ops.aten, "_test_optional_intlist") and not ruda_torch._C.has_privateuse1_kernel(
            "aten::_test_optional_intlist", ""
        ):
            call_cases.append(
                (
                    "aten::_test_optional_intlist",
                    a_i32_cpu,
                    a_i32_gpu,
                    lambda t: torch.ops.aten._test_optional_intlist.default(t, [10, 20, 30, 40]),
                )
            )

        for op_label, arg_cpu, arg_gpu, call_unimplemented in call_cases:
            with self.subTest(op=op_label):
                self.assertEqual(ruda_torch.get_fallback_mode(), "error")
                with self.assertRaises(NotImplementedError) as ctx:
                    call_unimplemented(arg_gpu)
                self.assertIn("RUDA GPU operator not implemented", str(ctx.exception))
                self.assertIn("CPU fallback is disabled", str(ctx.exception))

                ruda_torch.reset_fallback_stats()
                with ruda_torch.fallback_mode("cpu", warn=False):
                    self.assertEqual(ruda_torch.get_fallback_mode(), "cpu")
                    res_gpu = call_unimplemented(arg_gpu)
                self.assertEqual(ruda_torch.get_fallback_mode(), "error")
                self.assertEqual(res_gpu.device.type, "ruda")
                torch.testing.assert_close(res_gpu.cpu(), call_unimplemented(arg_cpu), rtol=1e-5, atol=1e-5)
                stats = ruda_torch.fallback_stats()
                self.assertGreaterEqual(stats["cpu_fallback_calls"], 1)
                self.assertIn(op_label, stats["cpu_fallback_ops"])

    def test_conv2d_im2col_tensor_core_forward_and_backward(self):
        dtypes = [torch.float16]
        if ruda_torch.is_bf16_supported():
            dtypes.append(torch.bfloat16)

        configs = [
            ((2, 32, 16, 16), (64, 32, 3, 3), dict(stride=1, padding=1, dilation=1, groups=1)),
            ((2, 32, 17, 15), (48, 32, 3, 3), dict(stride=2, padding=1, dilation=2, groups=1)),
            ((2, 32, 16, 16), (64, 16, 3, 3), dict(stride=1, padding=1, dilation=1, groups=2)),
        ]
        for dtype in dtypes:
            rtol, atol = (5e-3, 1e-2) if dtype == torch.float16 else (3e-2, 4e-2)
            for x_shape, w_shape, kw in configs:
                with self.subTest(dtype=dtype, x_shape=x_shape, w_shape=w_shape, kw=kw):
                    with mock.patch.dict(os.environ, {"RUDA_TORCH_CONV_IM2COL": "1"}):
                        torch.manual_seed(7)
                        x_ref = (torch.randn(x_shape, dtype=dtype) * 0.25).float().requires_grad_()
                        w_ref = (torch.randn(w_shape, dtype=dtype) * 0.25).float().requires_grad_()
                        b_ref = (torch.randn(w_shape[0], dtype=dtype) * 0.1).float().requires_grad_()
                        y_ref = F.conv2d(x_ref, w_ref, b_ref, **kw)
                        dy_ref = torch.randn(y_ref.shape, dtype=dtype) * 0.25

                        x_gpu = x_ref.detach().to(device="ruda:0", dtype=dtype).requires_grad_()
                        w_gpu = w_ref.detach().to(device="ruda:0", dtype=dtype).requires_grad_()
                        b_gpu = b_ref.detach().to(device="ruda:0", dtype=dtype).requires_grad_()
                        dy_gpu = dy_ref.to(device="ruda:0", dtype=dtype)

                        ruda_torch.synchronize()
                        before = ruda_torch.execution_stats()
                        y_gpu = F.conv2d(x_gpu, w_gpu, b_gpu, **kw)
                        if kw["groups"] == 1:
                            y_gpu.backward(dy_gpu)
                        ruda_torch.synchronize()
                        after = ruda_torch.execution_stats()

                        self.assertGreater(after["rublas_calls"], before["rublas_calls"])
                        self.assertEqual(after["scalar_matmul_calls"], before["scalar_matmul_calls"])
                        self.assertEqual(before["host_to_device_bytes"], after["host_to_device_bytes"])
                        self.assertEqual(before["device_to_host_bytes"], after["device_to_host_bytes"])

                        torch.testing.assert_close(y_gpu.float().cpu(), y_ref.detach(), rtol=rtol, atol=atol)
                        if kw["groups"] == 1:
                            y_ref.backward(dy_ref.float())
                            torch.testing.assert_close(x_gpu.grad.float().cpu(), x_ref.grad, rtol=rtol, atol=atol)
                            torch.testing.assert_close(w_gpu.grad.float().cpu(), w_ref.grad, rtol=rtol, atol=atol)
                            torch.testing.assert_close(b_gpu.grad.float().cpu(), b_ref.grad, rtol=rtol, atol=atol)

    def test_packed_linear_auto_tensor_core_and_checkpoint_preservation(self):
        torch.manual_seed(19)
        lin = nn.Linear(128, 96, bias=True).to(device="ruda:0", dtype=torch.float16)
        packed_scalar = ruda_torch.PackedLinear.from_linear(lin, format="int4", group_size=32, strategy="scalar")
        packed_auto = ruda_torch.PackedLinear(
            packed_scalar.packed_weight, packed_scalar.bias, strategy="auto"
        )

        # Decode (M=2 < 8 -> scalar path) & Prefill (M=32 >= 8 -> Tensor Core MMA path)
        for m in (2, 32):
            x_s = (torch.randn(m, 128, device="ruda:0", dtype=torch.float16) * 0.5).requires_grad_()
            x_a = x_s.detach().clone().requires_grad_()
            y_s = packed_scalar(x_s)
            y_a = packed_auto(x_a)
            torch.testing.assert_close(y_a.cpu(), y_s.cpu(), rtol=5e-3, atol=1e-2)
            grad = torch.randn_like(y_s) * 0.25
            y_s.backward(grad)
            y_a.backward(grad)
            torch.testing.assert_close(x_a.grad.cpu(), x_s.grad.cpu(), rtol=5e-3, atol=1e-2)

        # optimize_transformers_inference upgrades runtime strategy without mutating get_extra_state
        wrapper = nn.Sequential(copy.deepcopy(packed_scalar))
        before_state = wrapper[0].get_extra_state()
        _, opt_rep = ruda_torch.optimize_transformers_inference(wrapper, return_report=True)
        self.assertEqual(opt_rep.packed_linear_auto_tc, 1)
        self.assertEqual(wrapper[0].get_extra_state(), before_state)
        self.assertEqual(before_state["version"], 1)


if __name__ == "__main__":
    unittest.main()
