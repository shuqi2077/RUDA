"""Mathematical equivalence and structural contract tests for ``ruda_torch.inference_opt``."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
import sys
import types

import pytest
import torch
from torch import nn

NAME = "ruda_inference_opt_host_test"
package = types.ModuleType(NAME)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "ruda_torch")]
package._training_fusion_available = False
sys.modules[NAME] = package

inference_opt = importlib.import_module(NAME + ".inference_opt")
ttir_mod_path = Path(__file__).resolve().parents[3] / "ruda-triton" / "python"
if str(ttir_mod_path) not in sys.path:
    sys.path.insert(0, str(ttir_mod_path))


def _reference_decode_attend(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    topi: torch.Tensor,
    bias: torch.Tensor,
    valid: torch.Tensor,
    q_pos: torch.Tensor,
    block_size: int,
    local_window: int,
    scale: float,
) -> torch.Tensor:
    """Exact copy of Unlimited-OCR-2's ``_decode_attend`` full-sequence FP32 reference."""
    mask_neg = -1.0e9
    bsz, heads, lq, _ = q.shape
    seq_len = k_all.shape[2]
    nblk = (seq_len + block_size - 1) // block_size
    kpos = torch.arange(seq_len, device=q.device)
    src = torch.where(valid, bias, bias.new_full((), mask_neg))
    blk = torch.full((bsz, lq, nblk), mask_neg, device=q.device, dtype=torch.float32)
    blk = blk.scatter(-1, topi.long(), src.float())
    base = blk.index_select(-1, kpos // block_size)
    qp = q_pos[:, :, None]
    causal = kpos[None, None, :] <= qp
    local = causal & (kpos[None, None, :] > (qp - local_window))
    keep = causal & (local | (base > mask_neg * 0.5))
    m = torch.where(local, torch.zeros_like(base), base).masked_fill(~keep, float("-inf"))
    kk, vv = k_all.float(), v_all.float()
    if kk.shape[1] != heads:
        rep = heads // kk.shape[1]
        kk = kk.repeat_interleave(rep, dim=1)
        vv = vv.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q.float(), kk.transpose(-1, -2)) * scale + m[:, None]
    return torch.matmul(torch.softmax(scores, dim=-1), vv)


@pytest.mark.parametrize(
    "seq_len,heads,kv_heads,overlap_local",
    [
        (2048, 10, 10, False),
        (2077, 8, 2, True),  # non-multiple of block_size + GQA + remote block overlapping local window
        (256, 4, 4, False),  # short sequence <= sub_len fallback
    ],
)
def test_sparse_kv_gather_decode_matches_full_sequence_reference(
    seq_len: int, heads: int, kv_heads: int, overlap_local: bool
):
    torch.manual_seed(42)
    block_size = 32
    local_window = 128
    k_blocks = 12
    dim = 64
    nblk = (seq_len + block_size - 1) // block_size

    q = torch.randn(1, heads, 1, dim, dtype=torch.bfloat16)
    k_all = torch.randn(1, kv_heads, seq_len, dim, dtype=torch.bfloat16)
    v_all = torch.randn(1, kv_heads, seq_len, dim, dtype=torch.bfloat16)

    scores = torch.randn(1, 1, nblk)
    topi = scores.topk(min(k_blocks, nblk), dim=-1).indices
    if overlap_local and nblk >= 3:
        # Force one selected block to straddle the `qp - local_window` boundary
        # to verify zero double-counting between remote and local slots.
        straddle_blk = (seq_len - 1 - local_window) // block_size
        if int((topi == straddle_blk).sum()) == 0:
            topi[0, 0, 0] = straddle_blk

    bias = torch.randn(1, 1, topi.shape[-1], dtype=torch.float32) * 0.5
    valid = torch.ones_like(topi, dtype=torch.bool)
    valid[0, 0, -1] = False  # include an invalid slot
    q_pos = torch.tensor([[seq_len - 1]], dtype=torch.int64)
    scale = dim**-0.5

    expected = _reference_decode_attend(
        q, k_all, v_all, topi, bias, valid, q_pos, block_size, local_window, scale
    )
    actual = inference_opt.sparse_kv_gather_decode_attend(
        q, k_all, v_all, topi, bias, valid, q_pos, block_size, local_window, scale
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_modulelist_moe_packing_preserves_state_dict_and_matches_loop_output():
    class CustomSwiGLUExpert(nn.Module):
        def __init__(self, hidden: int = 16, inter: int = 24) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    class CustomDeepseekStyleMoE(nn.Module):
        def __init__(self, num_experts: int = 8, top_k: int = 3) -> None:
            super().__init__()
            self.ep_size = 1
            self.top_k = top_k
            self.experts = nn.ModuleList([CustomSwiGLUExpert() for _ in range(num_experts)])
            self.shared_experts = CustomSwiGLUExpert(16, 32)
            self.gate = nn.Linear(16, num_experts, bias=False)

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            orig_shape = hidden_states.shape
            logits = self.gate(hidden_states).view(-1, len(self.experts))
            weights, indices = torch.softmax(logits.float(), dim=-1).topk(self.top_k, dim=-1)
            routed = self.moe_infer(hidden_states.view(-1, orig_shape[-1]), indices, weights)
            return routed.view(*orig_shape) + self.shared_experts(hidden_states)

        @torch.no_grad()
        def moe_infer(
            self, x: torch.Tensor, topk_ids: torch.Tensor, topk_weight: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(x, dtype=torch.float32)
            for slot in range(topk_ids.shape[1]):
                ids = topk_ids[:, slot]
                w = topk_weight[:, slot : slot + 1]
                for idx, expert in enumerate(self.experts):
                    mask = ids == idx
                    if mask.any():
                        out[mask] += expert(x[mask]).float() * w[mask]
            return out.to(x.dtype)

    torch.manual_seed(19)
    ref_model = CustomDeepseekStyleMoE().to(torch.bfloat16).eval()
    opt_model = copy.deepcopy(ref_model)
    orig_state = {k: v.clone() for k, v in opt_model.state_dict().items()}

    opt_model._ruda_allow_cpu_grouped_test = True
    _, report = inference_opt.optimize_transformers_inference(opt_model, return_report=True)
    assert report.moe_blocks == 1
    assert report.swiglu_mlps == 1  # shared_experts fused, routed experts packed

    x = torch.randn(3, 5, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        expected = ref_model(x)
        actual = opt_model(x)
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    # Also verify single-token decode (tokens == 1) fast path equivalence.
    x_decode = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    with torch.no_grad():
        torch.testing.assert_close(opt_model(x_decode), ref_model(x_decode), rtol=1e-2, atol=1e-2)

    # Verify parameter view rebinding preserved exact state_dict keys, shapes, and values.
    new_state = opt_model.state_dict()
    assert tuple(new_state.keys()) == tuple(orig_state.keys())
    for key in orig_state:
        torch.testing.assert_close(new_state[key], orig_state[key], rtol=0, atol=0)
    assert (
        opt_model.experts[0].gate_proj.weight.untyped_storage().data_ptr()
        == opt_model._ruda_packed_moe_banks[0].untyped_storage().data_ptr()
    )

    # Verify `.to(...)` / `_apply` transfers only the packed banks and rebinds views.
    opt_fp32 = opt_model.to(torch.float32)
    assert opt_fp32._ruda_packed_moe_banks[0].dtype == torch.float32
    assert (
        opt_fp32.experts[0].gate_proj.weight.untyped_storage().data_ptr()
        == opt_fp32._ruda_packed_moe_banks[0].untyped_storage().data_ptr()
    )
    assert tuple(opt_fp32.state_dict().keys()) == tuple(orig_state.keys())
    with torch.no_grad():
        torch.testing.assert_close(
            opt_fp32(x.float()), ref_model.to(torch.float32)(x.float()), rtol=1e-4, atol=1e-4
        )


def test_rmsnorm_classifier_distinguishes_standard_and_gemma_norms():
    class StandardCustomRMSNorm(nn.Module):
        def __init__(self, dim: int = 16, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.variance_epsilon = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            dt = x.dtype
            xf = x.float()
            return self.weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)).to(dt)

    class _GemmaRMSNorm(nn.Module):
        def __init__(self, dim: int = 16, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            return (normed * (1.0 + self.weight.float())).type_as(x)

    wrapper = nn.Sequential(StandardCustomRMSNorm(), _GemmaRMSNorm())
    _, report = inference_opt.optimize_transformers_inference(wrapper, return_report=True)
    assert report.rms_norms == 1
    assert report.gemma_rms_norms == 1


def test_layernormfp32_fusion_and_uocr_batch_bucket_selection():
    class LayerNormfp32(nn.LayerNorm):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig = x.dtype
            return super().forward(x.to(torch.float32)).to(orig)

    mod = nn.Sequential(LayerNormfp32(16))
    _, report = inference_opt.optimize_transformers_inference(mod, return_report=True)
    assert report.fp32_layernorms == 1
    x = torch.randn(2, 4, 16, dtype=torch.float16)
    torch.testing.assert_close(
        mod(x),
        torch.nn.functional.layer_norm(x.float(), (16,), mod[0].weight.float(), mod[0].bias.float(), mod[0].eps).half(),
        rtol=1e-3,
        atol=1e-3,
    )
    assert inference_opt._choose_graph_batch_bucket(1) == 1
    assert inference_opt._choose_graph_batch_bucket(3) == 4
    assert inference_opt._choose_graph_batch_bucket(12) == 16
    assert inference_opt._choose_graph_capacity_bucket(1, 2900) == 4096
    assert inference_opt._choose_graph_capacity_bucket(16, 1850) == 2048
    assert inference_opt._choose_graph_capacity_bucket(1, 20000) is None


def test_triton_ttir_block_pointer_lowering_emits_valid_simt_ir():
    from ruda_triton.lower import lower

    sample_ttir = """
    module {
      tt.func public @block_ptr_accum(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %M: i32, %N: i32) {
        %c0_i32 = arith.constant 0 : i32
        %c16_i32 = arith.constant 16 : i32
        %c1_i64 = arith.constant 1 : i64
        %m64 = arith.extsi %M : i32 to i64
        %n64 = arith.extsi %N : i32 to i64
        %p0 = tt.make_tensor_ptr %in_ptr, [%m64, %n64], [%n64, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<8x16xf32>>
        %z = arith.constant dense<0.000000e+00> : tensor<8x16xf32>
        %acc_fin, %p_fin = scf.for %k = %c0_i32 to %N step %c16_i32 iter_args(%acc = %z, %p = %p0) -> (tensor<8x16xf32>, !tt.ptr<tensor<8x16xf32>>) : i32 {
          %tile = tt.load %p {boundaryCheck = array<i32: 0, 1>, padding = 1 : i32} : !tt.ptr<tensor<8x16xf32>>
          %next_acc = arith.addf %acc, %tile : tensor<8x16xf32>
          %next_p = tt.advance %p, [%c0_i32, %c16_i32] : <tensor<8x16xf32>>
          scf.yield %next_acc, %next_p : tensor<8x16xf32>, !tt.ptr<tensor<8x16xf32>>
        }
        %out_bp = tt.make_tensor_ptr %out_ptr, [%m64, %c16_i32], [%c16_i32, %c1_i64], [%c0_i32, %c0_i32] {order = array<i32: 1, 0>} : <tensor<8x16xf32>>
        tt.store %out_bp, %acc_fin {boundaryCheck = array<i32: 0, 1>} : !tt.ptr<tensor<8x16xf32>>
        tt.return
      }
    }
    """
    lowered, arg_kinds = lower(sample_ttir, num_warps=4)
    assert lowered["name"] == "block_ptr_accum"
    assert lowered["num_ptrs"] == 2
    assert lowered["scalars"] == ["i32", "i32"]
    assert len(arg_kinds) == 4
    assert any(stmt["k"] == "loop" for stmt in lowered["body"])


def test_fast_dash_route_select_and_incremental_headcls_match_reference():
    torch.manual_seed(123)

    def ref_entmax15(X: torch.Tensor) -> torch.Tensor:
        max_val, _ = X.max(dim=-1, keepdim=True)
        Xh = (X - max_val) / 2.0
        Xsrt, _ = torch.sort(Xh, descending=True, dim=-1)
        rho = torch.arange(1, X.size(-1) + 1, device=X.device, dtype=X.dtype).view(1, 1, -1)
        mean = Xsrt.cumsum(-1) / rho
        mean_sq = (Xsrt**2).cumsum(-1) / rho
        ss = rho * (mean_sq - mean**2)
        delta_nz = torch.clamp((1.0 - ss) / rho, min=0.0)
        tau = mean - torch.sqrt(delta_nz)
        support_size = (tau <= Xsrt).sum(-1, keepdim=True).clamp(min=1)
        tau_star = tau.gather(-1, support_size - 1)
        return torch.clamp(Xh - tau_star, min=0.0) ** 2

    def ref_route_select(block_scores, block_cand, p):
        remote = block_scores > -0.5e9
        cand = remote if block_cand is None else (remote & block_cand)
        cand = torch.where(~cand.any(dim=-1, keepdim=True), remote, cand)
        x = torch.where(cand, block_scores * p["idx_scale"], block_scores.new_full((), -1.0e4))
        nblk = x.shape[-1]
        m = max(1, min(int(p["topm"]), nblk))
        xv, xi = x.topk(m, dim=-1)
        prior = ref_entmax15(xv)
        is_cand = cand.gather(-1, xi)
        k = max(1, min(int(p["K"]), m))
        xi, prior, valid = xi[..., :k], prior[..., :k], is_cand[..., :k]
        logp = torch.log(prior.clamp_min(p["floor"]))
        cnt = valid.sum(dim=-1, keepdim=True).clamp(min=1)
        mu = torch.where(valid, logp, torch.zeros_like(logp)).sum(dim=-1, keepdim=True) / cnt
        bias = torch.where(valid, (logp - mu) * (1.0 / p["sigma"]), torch.zeros_like(logp))
        return xi, bias.float(), valid

    params = {"idx_scale": 0.18, "floor": 0.01, "sigma": 1.0, "K": 12, "topm": 16}
    for all_masked in (False, True):
        sc = torch.full((1, 1, 28), -1.0e9, dtype=torch.float32)
        if not all_masked:
            sc[:, :, :22] = torch.randn(1, 1, 22) * 3.0
        cand = torch.zeros((1, 1, 28), dtype=torch.bool)
        cand[:, :, :18] = True
        r_xi, r_b, r_v = ref_route_select(sc, cand, params)
        f_xi, f_b, f_v = inference_opt.fast_dash_route_select(sc, cand, params)
        assert torch.equal(r_xi, f_xi)
        assert torch.equal(r_v, f_v)
        torch.testing.assert_close(f_b, r_b, rtol=1e-5, atol=1e-5)

    # Verify incremental head_cls block summary cache across 40 decode steps (crosses block boundary 32).
    class DummyRouter:
        block_size = 32
        local_blocks = 4
        head_cls = nn.Parameter(torch.randn(64))

    class DummyCache:
        pass

    router = DummyRouter()
    cache = DummyCache()
    idx_k_full = torch.randn(1, 300, 64, dtype=torch.float32)
    for step_s in range(260, 300):
        idx_q = torch.randn(1, 1, 64, dtype=torch.float32)
        q_pos = torch.tensor([[step_s - 1]], dtype=torch.int64)
        nblk = (step_s + 31) // 32
        sub_k = idx_k_full[:, :step_s, :]
        actual_sc = inference_opt._fast_block_scores_headcls_decode(
            router, idx_q, sub_k, q_pos, nblk, cache, layer_idx=0
        )
        # Reference full-recompute head_cls
        sp = nblk * 32
        kk = torch.nn.functional.pad(sub_k, (0, 0, 0, sp - step_s)).view(1, nblk, 32, 64)
        vmask = torch.nn.functional.pad(
            torch.ones(1, step_s, dtype=torch.bool), (0, sp - step_s), value=False
        ).view(1, nblk, 32)
        inv_s = 64**-0.5
        aw = ((kk * router.head_cls.view(1, 1, 1, 64)).sum(-1) * inv_s).clamp(-1e4, 1e4)
        rm = torch.where(vmask, aw, aw.new_full((), torch.finfo(aw.dtype).min)).amax(-1, keepdim=True)
        e = torch.exp(aw - rm) * vmask.float()
        w = e / e.sum(-1, keepdim=True).clamp_min(1e-6)
        k_bar = (w.unsqueeze(-1) * kk).sum(dim=2)
        z = (torch.matmul(idx_q, k_bar.transpose(-1, -2)) * inv_s).clamp(-1e4, 1e4)
        keep = (torch.arange(nblk).view(1, 1, nblk) <= ((q_pos // 32) - 4)[:, :, None]) & vmask.any(-1)[:, None, :]
        ref_sc = z.masked_fill(~keep, -1.0e9)
        torch.testing.assert_close(actual_sc, ref_sc, rtol=1e-5, atol=1e-5)


class _ToyDenseAttention(nn.Module):
    def __init__(self, hidden: int = 32, q_out: int = 32, kv_out: int = 16, bias_mode: str = "none"):
        super().__init__()
        q_b = bias_mode in ("all", "mixed")
        k_b = bias_mode == "all"
        v_b = bias_mode in ("all", "mixed")
        self.q_proj = nn.Linear(hidden, q_out, bias=q_b)
        self.k_proj = nn.Linear(hidden, kv_out, bias=k_b)
        self.v_proj = nn.Linear(hidden, kv_out, bias=v_b)
        self.o_proj = nn.Linear(q_out, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        kv = torch.cat((k, v), dim=-1)
        return self.o_proj(q + kv)


class _ToySwiGLUMLP(nn.Module):
    def __init__(self, hidden: int = 32, inter: int = 48):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def test_dense_qkv_and_swiglu_packing_preserve_state_dict_views_and_parity():
    torch.manual_seed(77)
    for bias_mode in ("none", "all", "mixed"):
        block = nn.ModuleDict(
            {
                "self_attn": _ToyDenseAttention(32, 32, 16, bias_mode=bias_mode),
                "mlp": _ToySwiGLUMLP(32, 48),
            }
        ).eval()
        orig_sd = {k: v.clone() for k, v in block.state_dict().items()}
        x = torch.randn(2, 11, 32, dtype=torch.float32)
        with torch.no_grad():
            ref = block["mlp"](block["self_attn"](x))

        _, report = inference_opt.optimize_transformers_inference(
            block,
            fuse_moe=False,
            chunk_kv_cache=False,
            fast_sdpa=False,
            bypass_causal_mask=False,
            return_report=True,
        )
        assert report.packed_qkv_attentions == 1
        assert report.packed_swiglu_mlps == 1

        # state_dict keys and values must remain unchanged (no packed buffer leak).
        after_sd = block.state_dict()
        assert set(after_sd.keys()) == set(orig_sd.keys())
        for k, v in orig_sd.items():
            torch.testing.assert_close(after_sd[k], v)

        attn = block["self_attn"]
        mlp = block["mlp"]
        assert attn.q_proj.weight.data_ptr() == attn._buffers["_ruda_qkv_bank"].data_ptr()
        assert mlp.gate_proj.weight.data_ptr() == mlp._buffers["_ruda_dense_gu_bank"].data_ptr()

        # Verify _apply hook rebinds views across dtype conversions without duplicating storage.
        block.to(dtype=torch.float64)
        assert attn.q_proj.weight.dtype == torch.float64
        assert attn.q_proj.weight.data_ptr() == attn._buffers["_ruda_qkv_bank"].data_ptr()
        assert mlp.gate_proj.weight.data_ptr() == mlp._buffers["_ruda_dense_gu_bank"].data_ptr()
        block.to(dtype=torch.float32)

        attn._ruda_allow_cpu_packed_test = True
        mlp._ruda_allow_cpu_packed_test = True
        assert attn.q_proj.weight.requires_grad is True
        assert mlp.gate_proj.weight.requires_grad is True
        linear_calls = 0
        orig_linear = torch.nn.functional.linear

        def _counting_linear(*a, **kw):
            nonlocal linear_calls
            linear_calls += 1
            return orig_linear(*a, **kw)

        inference_opt.F.linear = _counting_linear
        try:
            with torch.inference_mode():
                out = mlp(attn(x))
        finally:
            inference_opt.F.linear = orig_linear
        # 7 separate projections (q, k, v, o, gate, up, down) collapse to 4 GEMMs.
        assert linear_calls == 4
        assert getattr(attn, "_ruda_ephemeral_kv", None) is None
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-5)


def test_decoder_causal_mask_bypass_and_warmup_contract():
    class _DummyConfig:
        vocab_size = 64
        is_encoder_decoder = False
        layer_types = ["full_attention", "sliding_attention"]

    class _DummyDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _DummyConfig()
            self.emb = nn.Embedding(64, 16)
            self.layers = nn.ModuleList([nn.Linear(16, 16)])
            self.last_mask = "unset"

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            use_cache=None,
            output_attentions=False,
        ):
            self.last_mask = attention_mask
            src = self.emb(input_ids) if input_ids is not None else inputs_embeds
            return self.layers[0](src)

    dec = _DummyDecoder().eval()
    assert inference_opt._install_decoder_causal_mask_bypass(dec) is True

    # Warmup helper runs requested buckets under inference_mode and restores eval/train mode.
    stats = inference_opt.warmup(dec, seq_lengths=(8, 16), batch_size=2, device="cpu")
    assert stats["seq_lengths"] == [8, 16]
    assert set(stats["bucket_ms"].keys()) == {8, 16}


def test_sliding_window_sdpa_cpu_and_gpu_parity():
    try:
        import ruda_torch
    except Exception:
        pytest.skip("ruda_torch native extension not built in this environment")

    torch.manual_seed(2026)
    # 1. CPU contract check across edge window sizes (W=1, W=17, W=64 >= L).
    q_cpu = torch.randn(2, 4, 48, 32, dtype=torch.float32)
    k_cpu = torch.randn(2, 2, 48, 32, dtype=torch.float32)
    v_cpu = torch.randn(2, 2, 48, 32, dtype=torch.float32)
    for w in (1, 17, 64):
        row = torch.arange(48).unsqueeze(-1)
        col = torch.arange(48).unsqueeze(0)
        mask4d = ((col <= row) & (row < col + w)).view(1, 1, 48, 48)
        expected = ruda_torch.scaled_dot_product_attention(
            q_cpu, k_cpu, v_cpu, attn_mask=mask4d, is_causal=False, enable_gqa=True
        )
        actual = ruda_torch.scaled_dot_product_attention(
            q_cpu, k_cpu, v_cpu, is_causal=True, enable_gqa=True, window_size=w
        )
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    # 2. Native RUDA Tensor Core sliding-window Flash Prefill check on ruda:0.
    if not ruda_torch.is_available():
        return
    cap = ruda_torch.get_device_capability(0)
    dt = torch.bfloat16 if cap >= (8, 0) else torch.float16
    for seq_len, w in ((384, 128), (1024, 256)):
        q = torch.randn(1, 8, seq_len, 64, device="ruda:0", dtype=dt)
        k = torch.randn(1, 4, seq_len, 64, device="ruda:0", dtype=dt)
        v = torch.randn(1, 4, seq_len, 64, device="ruda:0", dtype=dt)
        with torch.no_grad():
            out_ruda = ruda_torch.scaled_dot_product_attention(
                q, k, v, is_causal=True, enable_gqa=True, window_size=w
            ).cpu().float()
        row = torch.arange(seq_len).unsqueeze(-1)
        col = torch.arange(seq_len).unsqueeze(0)
        allow = ((col <= row) & (row < col + w)).view(1, 1, seq_len, seq_len)
        q_ref = q.cpu().float()
        k_ref = k.cpu().float().repeat_interleave(2, dim=1)
        v_ref = v.cpu().float().repeat_interleave(2, dim=1)
        scores = (q_ref @ k_ref.transpose(-1, -2)) * (64**-0.5)
        scores = scores.masked_fill(~allow, float("-inf"))
        ref = torch.softmax(scores, dim=-1) @ v_ref
        tol = 2e-2 if dt == torch.bfloat16 else 5e-3
        torch.testing.assert_close(out_ruda, ref, rtol=tol, atol=tol)
