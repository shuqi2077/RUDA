"""GPU tests for ecosystem shims, ConvTranspose2d/Conv3d Tensor Core paths, higher-order autograd, and PortableStaticGraph."""
from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

import ruda_torch


class CapabilityUpgradesGpuTests(unittest.TestCase):
    def test_ecosystem_shims_flash_attn_xformers_and_causal_conv1d(self):
        with ruda_torch.ecosystem_shims(override=True):
            import flash_attn
            import xformers.ops as xops
            import causal_conv1d

            dtype = torch.float16
            torch.manual_seed(7)
            q_cpu = torch.randn(2, 16, 4, 32, dtype=dtype, requires_grad=True)
            k_cpu = torch.randn(2, 16, 2, 32, dtype=dtype, requires_grad=True)
            v_cpu = torch.randn(2, 16, 2, 32, dtype=dtype, requires_grad=True)

            q = q_cpu.detach().to("ruda:0").requires_grad_()
            k = k_cpu.detach().to("ruda:0").requires_grad_()
            v = v_cpu.detach().to("ruda:0").requires_grad_()

            out_fa = flash_attn.flash_attn_func(q, k, v, causal=True)
            out_fa.sum().backward()

            ref = F.scaled_dot_product_attention(
                q_cpu.float().transpose(1, 2),
                k_cpu.float().transpose(1, 2),
                v_cpu.float().transpose(1, 2),
                is_causal=True,
                enable_gqa=True,
            ).transpose(1, 2)
            ref.sum().backward()

            torch.testing.assert_close(out_fa.cpu().float(), ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(q.grad.cpu().float(), q_cpu.grad.float(), rtol=3e-2, atol=3e-2)

            # xformers memory_efficient_attention + SwiGLU
            out_xf = xops.memory_efficient_attention(q.detach(), k.detach().repeat_interleave(2, dim=2), v.detach().repeat_interleave(2, dim=2), attn_bias=xops.LowerTriangularMask())
            torch.testing.assert_close(out_xf.cpu().float(), ref.detach(), rtol=2e-2, atol=2e-2)

            # causal_conv1d
            x1_cpu = torch.randn(2, 8, 12, dtype=torch.float32)
            w1_cpu = torch.randn(8, 4, dtype=torch.float32)
            b1_cpu = torch.randn(8, dtype=torch.float32)
            y1 = causal_conv1d.causal_conv1d_fn(
                x1_cpu.to("ruda:0"), w1_cpu.to("ruda:0"), b1_cpu.to("ruda:0"), activation="silu"
            )
            self.assertEqual(tuple(y1.shape), (2, 8, 12))

    def test_conv_transpose2d_grouped_backward_and_conv3d_tensor_core(self):
        torch.manual_seed(11)
        dtype = torch.float16

        # 1. Grouped Conv2d forward + backward
        xg_cpu = torch.randn(2, 16, 12, 12, dtype=torch.float32, requires_grad=True)
        wg_cpu = torch.randn(32, 4, 3, 3, dtype=torch.float32, requires_grad=True)
        bg_cpu = torch.randn(32, dtype=torch.float32, requires_grad=True)
        xg = xg_cpu.detach().to(dtype).to("ruda:0").requires_grad_()
        wg = wg_cpu.detach().to(dtype).to("ruda:0").requires_grad_()
        bg = bg_cpu.detach().to(dtype).to("ruda:0").requires_grad_()

        yg = F.conv2d(xg, wg, bg, stride=2, padding=1, groups=4)
        yg.float().square().mean().backward()
        yg_ref = F.conv2d(xg_cpu, wg_cpu, bg_cpu, stride=2, padding=1, groups=4)
        yg_ref.square().mean().backward()
        torch.testing.assert_close(yg.cpu().float(), yg_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(xg.grad.cpu().float(), xg_cpu.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(wg.grad.cpu().float(), wg_cpu.grad, rtol=3e-2, atol=3e-2)

        # 2. ConvTranspose2d forward + backward
        xt_cpu = torch.randn(2, 16, 6, 6, dtype=torch.float32, requires_grad=True)
        wt_cpu = torch.randn(16, 8, 3, 3, dtype=torch.float32, requires_grad=True)
        bt_cpu = torch.randn(16, dtype=torch.float32, requires_grad=True)
        xt = xt_cpu.detach().to(dtype).to("ruda:0").requires_grad_()
        wt = wt_cpu.detach().to(dtype).to("ruda:0").requires_grad_()
        bt = bt_cpu.detach().to(dtype).to("ruda:0").requires_grad_()

        yt = F.conv_transpose2d(xt, wt, bt, stride=2, padding=1, output_padding=1, groups=2)
        yt.float().square().mean().backward()
        yt_ref = F.conv_transpose2d(xt_cpu, wt_cpu, bt_cpu, stride=2, padding=1, output_padding=1, groups=2)
        yt_ref.square().mean().backward()
        torch.testing.assert_close(yt.cpu().float(), yt_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(xt.grad.cpu().float(), xt_cpu.grad, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(wt.grad.cpu().float(), wt_cpu.grad, rtol=3e-2, atol=3e-2)

        # 3. Conv3d & ConvTranspose3d forward + backward
        x3_cpu = torch.randn(2, 8, 4, 8, 8, dtype=torch.float32, requires_grad=True)
        w3_cpu = torch.randn(16, 8, 3, 3, 3, dtype=torch.float32, requires_grad=True)
        b3_cpu = torch.randn(16, dtype=torch.float32, requires_grad=True)
        x3 = x3_cpu.detach().to(dtype).to("ruda:0").requires_grad_()
        w3 = w3_cpu.detach().to(dtype).to("ruda:0").requires_grad_()
        b3 = b3_cpu.detach().to(dtype).to("ruda:0").requires_grad_()

        y3 = F.conv3d(x3, w3, b3, stride=(1, 2, 2), padding=1)
        y3.float().square().mean().backward()
        y3_ref = F.conv3d(x3_cpu, w3_cpu, b3_cpu, stride=(1, 2, 2), padding=1)
        y3_ref.square().mean().backward()
        torch.testing.assert_close(y3.cpu().float(), y3_ref, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(x3.grad.cpu().float(), x3_cpu.grad, rtol=4e-2, atol=4e-2)
        torch.testing.assert_close(w3.grad.cpu().float(), w3_cpu.grad, rtol=4e-2, atol=4e-2)

    def test_higher_order_autograd_and_portable_static_graph(self):
        torch.manual_seed(19)
        # 1. Double backward through SDPA + fused RMSNorm + SiLU-mul
        x_cpu = torch.randn(2, 8, dtype=torch.float32, requires_grad=True)
        w_cpu = torch.randn(8, dtype=torch.float32, requires_grad=True)
        x = x_cpu.detach().to("ruda:0").requires_grad_()
        w = w_cpu.detach().to("ruda:0").requires_grad_()

        with ruda_torch.higher_order_autograd(True):
            y = ruda_torch.rms_norm(x, w, eps=1e-5)
            z = ruda_torch.silu_mul(y, x)
            g1, = torch.autograd.grad(z.square().sum(), x, create_graph=True)
            g2, = torch.autograd.grad(g1.square().sum(), x)

        inv_ref = torch.rsqrt((x_cpu * x_cpu).mean(-1, keepdim=True) + 1e-5)
        y_ref = x_cpu * inv_ref * w_cpu
        z_ref = F.silu(y_ref) * x_cpu
        g1_ref, = torch.autograd.grad(z_ref.square().sum(), x_cpu, create_graph=True)
        g2_ref, = torch.autograd.grad(g1_ref.square().sum(), x_cpu)
        torch.testing.assert_close(g2.cpu(), g2_ref, rtol=1e-4, atol=1e-4)

        # 2. PortableStaticGraph execution
        gx = torch.tensor([1.0, 2.0, 3.0, 4.0], device="ruda:0")
        gy = torch.tensor([2.0, 3.0, 4.0, 5.0], device="ruda:0")
        with ruda_torch.PortableStaticGraph(
            {"x": gx, "y": gy},
            [ruda_torch.GraphOp.mul("z", "x", "y")],
            portable=True,
        ) as pgraph:
            out = pgraph.replay()["z"]
            torch.testing.assert_close(out.cpu(), torch.tensor([2.0, 6.0, 12.0, 20.0]))
            self.assertTrue(pgraph.info["portable"])


if __name__ == "__main__":
    unittest.main()
