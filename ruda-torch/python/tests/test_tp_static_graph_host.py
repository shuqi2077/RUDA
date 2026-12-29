"""Host tests for TP StaticGraph layout planning, workspace reuse, sharding, and multi-rank parity."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types

import pytest
import torch

NAME = "ruda_tp_static_graph_host_pkg"
package = types.ModuleType(NAME)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "ruda_torch")]
package._graph_available = True
package._graph_tp_available = True
package._graph_tp_twoshot_available = True
package._graph_scale_available = True
package._graph_paged_kv_available = True
package._graph_paged_rotary_available = True
package._graph_fp8_available = True
sys.modules[NAME] = package

graph_spec = importlib.import_module(NAME + "._graph_spec")
graph_opt = importlib.import_module(NAME + "._graph_opt")
tp_mod = importlib.import_module(NAME + ".tp_static_graph")
paged_mod = importlib.import_module(NAME + ".paged_tp_engine")

TensorSpec = graph_spec.TensorSpec
GraphOp = graph_spec.GraphOp


def test_tp_all_reduce_and_residual_layout_and_non_pruning():
    inputs = {
        "x": TensorSpec((2, 32), "bfloat16"),
        "res": TensorSpec((2, 32), "bfloat16"),
        "comm": TensorSpec((24,), "int64"),
    }
    nodes = [
        GraphOp.copy("dead_copy", "x"),
        GraphOp.tp_all_reduce("unobserved_barrier", "x", "comm", slot=3),
        GraphOp.silu("act", "x"),
        GraphOp.tp_residual_all_reduce("out", "act", "res", "comm", slot=7),
    ]
    plan = graph_opt.prepare_plan(inputs, nodes, outputs=("out",), optimize=True, reuse_workspace=True)
    # dead_copy is pruned, but unobserved_barrier MUST NOT be pruned because peers synchronize on it.
    kinds = [n.kind for n in plan.nodes]
    assert "copy" not in kinds
    assert kinds == ["tp_all_reduce", "silu", "tp_residual_all_reduce"]
    assert plan.layout.words[0] == 219
    assert plan.layout.words[6] == 220
    # Verify (slot << 9) | comm_id encoding for op 220 (comm is input index 2, slot is 7).
    assert int(plan.layout.scalars[2]) == ((7 << 9) | 2)


def test_tp_all_reduce_rejects_invalid_comm_or_slot():
    good = {
        "x": TensorSpec((2, 16), "float32"),
        "res": TensorSpec((2, 16), "float32"),
        "comm": TensorSpec((24,), "int64"),
    }
    with pytest.raises(ValueError, match="slot"):
        GraphOp.tp_all_reduce("y", "x", "comm", slot=40000)
    with pytest.raises(ValueError, match="communicator descriptor"):
        bad_comm = {**good, "comm": TensorSpec((16,), "int64")}
        graph_spec.plan_layout(bad_comm, [GraphOp.tp_all_reduce("y", "x", "comm", slot=0)])
    with pytest.raises(ValueError, match="mismatch"):
        bad_res = {**good, "res": TensorSpec((2, 8), "float32")}
        graph_spec.plan_layout(
            bad_res, [GraphOp.tp_residual_all_reduce("y", "x", "res", "comm", slot=1)]
        )


def _simulate_multi_rank_plan(
    plan: graph_opt.ExecutionPlan,
    per_rank_inputs: list[dict[str, torch.Tensor]],
    *,
    kv_pool: Any = None,
) -> list[dict[str, torch.Tensor]]:
    """Execute an optimized/workspace-reused ExecutionPlan in lockstep across W simulated TP ranks."""
    world = len(per_rank_inputs)
    layout = plan.layout
    buffers: list[list[torch.Tensor]] = []
    kv_lookup: dict[tuple[int, int], int] = {}
    if kv_pool is not None:
        for r in range(world):
            for l_idx, desc_t in enumerate(kv_pool.kv_descriptors[r]):
                kv_lookup[(r, int(desc_t[1].item()))] = l_idx

    for r in range(world):
        rank_tensors = [per_rank_inputs[r][name].clone() for name in layout.names[: layout.inputs]]
        for idx in range(layout.inputs, len(layout.specs)):
            spec = layout.specs[idx]
            root = plan.storage_roots[idx]
            if root == idx:
                rank_tensors.append(torch.empty(spec.shape, dtype=getattr(torch, spec.dtype)))
            else:
                rank_tensors.append(rank_tensors[root])
        buffers.append(rank_tensors)

    for step_idx in range(len(layout.scalars)):
        out_idx = layout.inputs + step_idx
        op, a_idx, b_idx = layout.words[3 * step_idx : 3 * step_idx + 3]
        scalar = layout.scalars[step_idx]
        spec = layout.specs[out_idx]
        target_dtype = getattr(torch, spec.dtype)

        if op in (219, 220, 221, 222):
            if op in (221, 222):
                # Simulate exact Two-Shot Reduce-Scatter -> All-Gather chunk ownership across W ranks.
                flat_len = buffers[0][a_idx].numel()
                chunk = (flat_len + world - 1) // world
                staged = [buffers[r][a_idx].reshape(-1).float().clone() for r in range(world)]
                reduced_chunks: list[torch.Tensor] = []
                for owner in range(world):
                    c_start = min(owner * chunk, flat_len)
                    c_end = min(c_start + chunk, flat_len)
                    reduced_chunks.append(sum(staged[p][c_start:c_end] for p in range(world)))
                acc = torch.cat(reduced_chunks, dim=0).reshape(buffers[0][a_idx].shape)
            else:
                acc = sum(buffers[r][a_idx].float() for r in range(world))

            for r in range(world):
                reduced = acc.to(target_dtype)
                if op in (220, 222):
                    res_val = buffers[r][b_idx]
                    buffers[r][out_idx].copy_((reduced.float() + res_val.float()).to(target_dtype))
                else:
                    buffers[r][out_idx].copy_(reduced)
            continue

        for r in range(world):
            ts = buffers[r]
            a = ts[a_idx]
            out = ts[out_idx]
            if op == 0:
                out.copy_(a)
            elif op == 100:
                xf = a.float()
                normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + scalar)
                w = ts[b_idx]
                val = (normed.to(target_dtype) * w) if target_dtype == torch.float32 else (normed * w.float()).to(target_dtype)
                out.copy_(val)
            elif op == 101:
                act = torch.nn.functional.silu(a.float()).to(target_dtype)
                out.copy_((act.float() * ts[b_idx].float()).to(target_dtype))
            elif op == 173:
                out.copy_(a @ ts[b_idx].t())
            elif op == 196:
                out.copy_(torch.bmm(a, ts[b_idx].transpose(1, 2)))
            elif op == 30:
                out.copy_(torch.bmm(a, ts[b_idx]))
            elif op == 110:
                out.copy_((a.float() * scalar).to(target_dtype))
            elif op == 116:
                out.copy_((a.float() + scalar * ts[b_idx].float()).to(target_dtype))
            elif op == 102:
                out.copy_(torch.softmax(a.float(), dim=int(scalar)).to(target_dtype))
            elif op == 112:
                out.copy_(a.reshape(spec.shape))
            elif op == 114:
                out.copy_(a.to(target_dtype))
            elif op == 218:
                scales = ts[b_idx]
                br = int(scalar)
                rows, cols = a.shape
                bc = cols // (scales.numel() // (rows // br))
                s2d = scales.reshape(rows // br, cols // bc)
                deq = (
                    a.float().reshape(rows // br, br, cols // bc, bc)
                    * s2d.unsqueeze(1).unsqueeze(3)
                ).reshape(rows, cols)
                out.copy_(deq)
            elif op == 113:
                code = int(scalar)
                axes = tuple((code >> (3 * d)) & 7 for d in range(a.ndim))
                out.copy_(a.permute(axes).contiguous())
            elif op == 201:
                cos = ts[b_idx]
                sin = ts[int(scalar)]
                half = a.shape[-1] // 2
                x1, x2 = a[..., :half], a[..., half:]
                p1 = (x1.float() * cos[..., :half].float()).to(target_dtype)
                p2 = ((-x2.float()) * sin[..., :half].float()).to(target_dtype)
                p3 = (x2.float() * cos[..., half:].float()).to(target_dtype)
                p4 = (x1.float() * sin[..., half:].float()).to(target_dtype)
                out.copy_(
                    torch.cat(
                        ((p1.float() + p2.float()).to(target_dtype), (p3.float() + p4.float()).to(target_dtype)),
                        dim=-1,
                    )
                )
            elif op == 142:
                out.copy_(torch.cat((a, ts[b_idx]), dim=int(scalar)))
            elif op == 216:
                axis = int(scalar)
                repeats = spec.shape[axis] // a.shape[axis]
                out.copy_(a.repeat_interleave(repeats, dim=axis))
            elif op == 207:
                code = int(scalar)
                pa = tuple((code >> (3 * d)) & 7 for d in range(3))
                pb = tuple((code >> (9 + 3 * d)) & 7 for d in range(3))
                out.copy_(torch.bmm(a.permute(pa), ts[b_idx].permute(pb)))
            elif op == 217:
                b = ts[b_idx]
                variants = graph_spec.bmm_layout_variants(a.ndim)
                right_code, left_code = divmod(int(scalar), variants)

                def _materialize_bmm_layout(tensor: torch.Tensor, op_code: int, batch_total: int) -> torch.Tensor:
                    axes, repeat_pos = graph_spec.bmm_layout_axes(tensor.ndim, op_code)
                    p = tensor.permute(axes)
                    natural_batches = 1
                    for dim_sz in p.shape[:-2]:
                        natural_batches *= dim_sz
                    repeats = batch_total // natural_batches
                    p = p.unsqueeze(repeat_pos)
                    expanded_shape = list(p.shape)
                    expanded_shape[repeat_pos] = repeats
                    return p.expand(*expanded_shape).reshape(batch_total, p.shape[-2], p.shape[-1])

                lhs = _materialize_bmm_layout(a, left_code, spec.shape[0])
                rhs = _materialize_bmm_layout(b, right_code, spec.shape[0])
                out.copy_(torch.bmm(lhs, rhs))
            elif op == 223:
                assert kv_pool is not None
                v_new = ts[b_idx]
                desc = ts[int(scalar)]
                layer_idx = kv_lookup[(r, int(desc[1].item()))]
                k_pool = kv_pool.k_pages[r][layer_idx]
                v_pool = kv_pool.v_pages[r][layer_idx]
                bt = kv_pool.block_tables[r]
                sl = kv_pool.seq_lens[r]
                ql = kv_pool.query_lens[r]
                page_sz = kv_pool.page_size
                b_cnt, h_cnt, s_cnt, _ = a.shape
                out.zero_()
                for bi in range(b_cnt):
                    tot = int(sl[bi].item())
                    if tot <= 0:
                        continue
                    q_raw = int(ql[bi].item())
                    active_s = s_cnt if q_raw == -1 else q_raw
                    for si in range(active_s):
                        pos = (tot - active_s) + si
                        phys = int(bt[bi, pos // page_sz].item())
                        off = pos % page_sz
                        k_pool[phys, off].copy_(a[bi, :, si, :])
                        v_pool[phys, off].copy_(v_new[bi, :, si, :])
            elif op == 224:
                assert kv_pool is not None
                desc = ts[b_idx]
                layer_idx = kv_lookup[(r, int(desc[1].item()))]
                k_pool = kv_pool.k_pages[r][layer_idx]
                v_pool = kv_pool.v_pages[r][layer_idx]
                bt = kv_pool.block_tables[r]
                sl = kv_pool.seq_lens[r]
                ql = kv_pool.query_lens[r]
                page_sz = kv_pool.page_size
                b_cnt, qh_cnt, s_cnt, hd = a.shape
                kvh_cnt = kv_pool.local_kv_heads
                gqa_group = qh_cnt // kvh_cnt
                for bi in range(b_cnt):
                    tot = int(sl[bi].item())
                    q_raw = int(ql[bi].item())
                    active_s = s_cnt if q_raw == -1 else q_raw
                    if tot <= 0 or active_s == 0:
                        out[bi].zero_()
                        continue
                    k_seq = torch.empty((tot, kvh_cnt, hd), dtype=a.dtype)
                    v_seq = torch.empty((tot, kvh_cnt, hd), dtype=a.dtype)
                    for pos in range(tot):
                        phys = int(bt[bi, pos // page_sz].item())
                        off = pos % page_sz
                        k_seq[pos].copy_(k_pool[phys, off])
                        v_seq[pos].copy_(v_pool[phys, off])
                    out[bi].zero_()
                    for qh in range(qh_cnt):
                        kvh = qh // gqa_group
                        for si in range(active_s):
                            causal_len = (tot - active_s) + si + 1
                            q_vec = a[bi, qh, si].float()
                            k_mat = k_seq[:causal_len, kvh].float()
                            v_mat = v_seq[:causal_len, kvh].float()
                            scores = (k_mat @ q_vec) * float(scalar)
                            probs = torch.softmax(scores, dim=0)
                            out[bi, qh, si].copy_((probs @ v_mat).to(target_dtype))
            elif op == 225:
                assert kv_pool is not None
                cos_sin = ts[b_idx]
                desc = ts[int(scalar)]
                _ = kv_lookup[(r, int(desc[1].item()))]
                sl = kv_pool.seq_lens[r]
                ql = kv_pool.query_lens[r]
                b_cnt, h_cnt, s_cnt, hd = a.shape
                half = hd // 2
                out.zero_()
                for bi in range(b_cnt):
                    tot = int(sl[bi].item())
                    q_raw = int(ql[bi].item())
                    active_s = s_cnt if q_raw == -1 else q_raw
                    if tot <= 0 or active_s == 0:
                        continue
                    for si in range(active_s):
                        pos = (tot - active_s) + si
                        cos_row = cos_sin[pos, :hd]
                        sin_row = cos_sin[pos, hd : 2 * hd]
                        x_vec = a[bi, :, si, :]
                        x1, x2 = x_vec[:, :half], x_vec[:, half:]
                        p1 = (x1.float() * cos_row[:half].float()).to(target_dtype)
                        p2 = ((-x2.float()) * sin_row[:half].float()).to(target_dtype)
                        p3 = (x2.float() * cos_row[half:].float()).to(target_dtype)
                        p4 = (x1.float() * sin_row[half:].float()).to(target_dtype)
                        out[bi, :, si, :].copy_(
                            torch.cat(
                                (
                                    (p1.float() + p2.float()).to(target_dtype),
                                    (p3.float() + p4.float()).to(target_dtype),
                                ),
                                dim=-1,
                            )
                        )
            else:
                raise AssertionError(f"unhandled simulator op code {op}")

    return [
        {layout.names[i]: buffers[r][i].clone() for i in layout.output_indices}
        for r in range(world)
    ]


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_tp_decode_graph_dag_matches_sharded_and_unsharded_transformer_decode(world_size, dtype):
    torch.manual_seed(2026)
    batch_size = 2
    seq_len = 1
    cache_len = 5
    num_heads = 4
    num_kv_heads = 2  # Exercises both GQA sharded KV (world=2) and replicated KV (world=4)!
    head_dim = 8
    hidden = num_heads * head_dim
    inter = 64
    vocab = 48
    num_layers = 2

    def make_layer() -> tp_mod.TensorParallelLayerWeights:
        return tp_mod.TensorParallelLayerWeights(
            input_norm_weight=torch.randn(hidden, dtype=dtype) * 0.2 + 1.0,
            q_proj_weight=torch.randn(hidden, hidden, dtype=dtype) * 0.15,
            k_proj_weight=torch.randn(num_kv_heads * head_dim, hidden, dtype=dtype) * 0.15,
            v_proj_weight=torch.randn(num_kv_heads * head_dim, hidden, dtype=dtype) * 0.15,
            o_proj_weight=torch.randn(hidden, hidden, dtype=dtype) * 0.15,
            post_attention_norm_weight=torch.randn(hidden, dtype=dtype) * 0.2 + 1.0,
            gate_proj_weight=torch.randn(inter, hidden, dtype=dtype) * 0.15,
            up_proj_weight=torch.randn(inter, hidden, dtype=dtype) * 0.15,
            down_proj_weight=torch.randn(hidden, inter, dtype=dtype) * 0.15,
            q_proj_bias=torch.randn(hidden, dtype=dtype) * 0.05,
            k_proj_bias=torch.randn(num_kv_heads * head_dim, dtype=dtype) * 0.05,
            v_proj_bias=torch.randn(num_kv_heads * head_dim, dtype=dtype) * 0.05,
        )

    layers = [make_layer() for _ in range(num_layers)]
    final_norm = torch.randn(hidden, dtype=dtype) * 0.2 + 1.0
    lm_head = torch.randn(vocab, hidden, dtype=dtype) * 0.15

    x = torch.randn(batch_size, seq_len, hidden, dtype=dtype)
    cos = torch.randn(1, 1, seq_len, head_dim, dtype=dtype)
    sin = torch.randn(1, 1, seq_len, head_dim, dtype=dtype)
    mask = torch.zeros(1, seq_len, cache_len + seq_len, dtype=dtype)
    k_caches = [torch.randn(batch_size, num_kv_heads, cache_len, head_dim, dtype=dtype) for _ in range(num_layers)]
    v_caches = [torch.randn(batch_size, num_kv_heads, cache_len, head_dim, dtype=dtype) for _ in range(num_layers)]

    local_q = num_heads // world_size
    local_kv = (num_kv_heads // world_size) if num_kv_heads >= world_size else 1
    nodes, out_name = tp_mod.build_tp_decode_graph_ops(
        num_layers=num_layers,
        batch_size=batch_size,
        seq_len=seq_len,
        cache_len=cache_len,
        hidden_size=hidden,
        local_q_heads=local_q,
        local_kv_heads=local_kv,
        head_dim=head_dim,
        has_qkv_bias=True,
        has_final_norm=True,
        has_lm_head=True,
    )

    per_rank_inputs: list[dict[str, torch.Tensor]] = []
    for r in range(world_size):
        bindings: dict[str, torch.Tensor] = {
            "hidden": x.reshape(batch_size * seq_len, hidden),
            "cos": cos,
            "sin": sin,
            "attn_mask": mask,
            "comm": torch.zeros(24, dtype=torch.int64),
            "final_norm": final_norm,
            "lm_head": lm_head,
        }
        kv_rank = r if num_kv_heads >= world_size else (r // (world_size // num_kv_heads))
        kv_off = kv_rank * local_kv
        for l_idx, layer in enumerate(layers):
            p = f"l{l_idx}"
            sharded = tp_mod.shard_tp_layer_weights(
                layer,
                rank=r,
                world_size=world_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
            for k, v in sharded.items():
                bindings[f"{p}_{k}"] = v
            bindings[f"{p}_k_cache"] = k_caches[l_idx][:, kv_off : kv_off + local_kv].contiguous()
            bindings[f"{p}_v_cache"] = v_caches[l_idx][:, kv_off : kv_off + local_kv].contiguous()
        per_rank_inputs.append(bindings)

    specs = {
        k: TensorSpec(tuple(v.shape), str(v.dtype).removeprefix("torch."))
        for k, v in per_rank_inputs[0].items()
    }
    plan = graph_opt.prepare_plan(
        specs,
        nodes,
        outputs=(out_name,),
        optimize=True,
        reuse_workspace=True,
        layout_api=1,
        matmul_layout_api=6,
        rotary_api=1,
    )

    rank_outputs = _simulate_multi_rank_plan(plan, per_rank_inputs)
    expected_tp = tp_mod.reference_tp_decode_forward(
        x,
        layers,
        cos=cos,
        sin=sin,
        attn_mask=mask,
        k_caches=k_caches,
        v_caches=v_caches,
        final_norm_weight=final_norm,
        lm_head_weight=lm_head,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        world_size=world_size,
    )
    expected_single = tp_mod.reference_tp_decode_forward(
        x,
        layers,
        cos=cos,
        sin=sin,
        attn_mask=mask,
        k_caches=k_caches,
        v_caches=v_caches,
        final_norm_weight=final_norm,
        lm_head_weight=lm_head,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        world_size=1,
    )

    for r in range(world_size):
        actual = rank_outputs[r][out_name].reshape(batch_size, seq_len, vocab)
        tol_tp = 1e-5 if dtype == torch.float32 else 2e-2
        torch.testing.assert_close(actual, expected_tp, rtol=tol_tp, atol=tol_tp)
        tol_single = 1e-4 if dtype == torch.float32 else 4e-2
        torch.testing.assert_close(actual, expected_single, rtol=tol_single, atol=tol_single)


def test_large_graph_4096_scaling_and_extended_comm_id_encoding():
    # Legacy default scale_api=0 preserves exact 256-node cap, while scale_api=1 scales to 4096 nodes / 8192 tensors.
    assert graph_spec.encode_tp_residual_scalar(7, 2) == float((7 << 9) | 2)
    assert graph_spec.decode_tp_residual_scalar(float((7 << 9) | 2)) == (7, 2)
    ext_scalar = graph_spec.encode_tp_residual_scalar(95, 1743)
    assert int(ext_scalar) & (1 << 23)
    assert graph_spec.decode_tp_residual_scalar(ext_scalar) == (95, 1743)

    # Compile & optimize a 48-layer Paged-KV TP Transformer Decode graph (> 900 nodes, > 1,100 tensors)!
    num_layers = 48
    hidden = 32
    inter = 64
    nodes, out_name = paged_mod.build_paged_tp_decode_graph_ops(
        num_layers=num_layers,
        batch_size=8,
        seq_len=1,
        hidden_size=hidden,
        local_q_heads=2,
        local_kv_heads=1,
        head_dim=8,
        twoshot_threshold=128,  # batch*seq*hidden = 256 > 128 -> selects Two-Shot op 222!
    )
    assert len(nodes) > 900

    specs: dict[str, graph_spec.TensorSpec] = {
        "hidden": TensorSpec((8, hidden), "bfloat16"),
        "cos": TensorSpec((1, 1, 1, 8), "bfloat16"),
        "sin": TensorSpec((1, 1, 1, 8), "bfloat16"),
        "comm": TensorSpec((24,), "int64"),
        "final_norm": TensorSpec((hidden,), "bfloat16"),
        "lm_head": TensorSpec((40, hidden), "bfloat16"),
    }
    for l_idx in range(num_layers):
        p = f"l{l_idx}"
        specs[f"{p}_in_norm"] = TensorSpec((hidden,), "bfloat16")
        specs[f"{p}_q_w"] = TensorSpec((16, hidden), "bfloat16")
        specs[f"{p}_k_w"] = TensorSpec((8, hidden), "bfloat16")
        specs[f"{p}_v_w"] = TensorSpec((8, hidden), "bfloat16")
        specs[f"{p}_o_w"] = TensorSpec((hidden, 16), "bfloat16")
        specs[f"{p}_post_norm"] = TensorSpec((hidden,), "bfloat16")
        specs[f"{p}_gate_w"] = TensorSpec((inter, hidden), "bfloat16")
        specs[f"{p}_up_w"] = TensorSpec((inter, hidden), "bfloat16")
        specs[f"{p}_down_w"] = TensorSpec((hidden, inter), "bfloat16")
        specs[f"{p}_kv_desc"] = TensorSpec((16,), "int64")

    with pytest.raises(ValueError, match="256 nodes"):
        graph_opt.prepare_plan(specs, nodes, outputs=(out_name,), scale_api=0)

    plan = graph_opt.prepare_plan(
        specs,
        nodes,
        outputs=(out_name,),
        optimize=True,
        reuse_workspace=True,
        layout_api=1,
        matmul_layout_api=6,
        rotary_api=1,
        scale_api=1,
    )
    op_codes = plan.layout.words[::3]
    assert len(plan.nodes) > 900
    assert op_codes.count(222) == 2 * num_layers  # Two-Shot residual all-reduce per sublayer!
    assert op_codes.count(223) == num_layers      # None of the 48 paged_kv_write nodes pruned!
    assert op_codes.count(224) == num_layers      # 48 paged_decode_attention nodes!
    # 48 tiny 2-byte paged_kv_write leaf tokens + 16 reused feature slabs = 64 << 914 unshared slots!
    assert plan.workspace_allocations <= 64
    assert plan.workspace_bytes < plan.original_workspace_bytes // 15


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_paged_kv_multistep_dynamic_batch_and_twoshot_tp_parity(world_size):
    torch.manual_seed(4096)
    dtype = torch.float32
    num_heads = 4
    num_kv_heads = 2  # Exercises MHA/GQA sharded KV (world=2) and replicated KV (world=4)!
    head_dim = 8
    hidden = num_heads * head_dim
    inter = 64
    vocab = 32
    num_layers = 2
    bucket_batch = 4
    page_size = 3  # Small page size forces non-contiguous multi-page boundary crossings!

    layers = [
        tp_mod.TensorParallelLayerWeights(
            input_norm_weight=torch.randn(hidden, dtype=dtype) * 0.15 + 1.0,
            q_proj_weight=torch.randn(hidden, hidden, dtype=dtype) * 0.15,
            k_proj_weight=torch.randn(num_kv_heads * head_dim, hidden, dtype=dtype) * 0.15,
            v_proj_weight=torch.randn(num_kv_heads * head_dim, hidden, dtype=dtype) * 0.15,
            o_proj_weight=torch.randn(hidden, hidden, dtype=dtype) * 0.15,
            post_attention_norm_weight=torch.randn(hidden, dtype=dtype) * 0.15 + 1.0,
            gate_proj_weight=torch.randn(inter, hidden, dtype=dtype) * 0.15,
            up_proj_weight=torch.randn(inter, hidden, dtype=dtype) * 0.15,
            down_proj_weight=torch.randn(hidden, inter, dtype=dtype) * 0.15,
        )
        for _ in range(num_layers)
    ]
    final_norm = torch.randn(hidden, dtype=dtype) * 0.15 + 1.0
    lm_head = torch.randn(vocab, hidden, dtype=dtype) * 0.15

    pool = paged_mod.PagedKvPool(
        num_layers=num_layers,
        num_pages=32,
        page_size=page_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_batch_size=bucket_batch,
        max_seq_len=32,
        devices=["cpu"] * world_size,
        dtype=dtype,
    )

    # Create 3 sequences with distinct prompt lengths (4, 7, 2) crossing multiple physical pages!
    prompt_lens = {101: 4, 202: 7, 303: 2}
    # Scramble free-page order slightly by allocating & freeing a temp sequence so physical pages are non-sequential!
    pool.allocate_sequence(999, 5)
    hist_k: dict[int, list[torch.Tensor]] = {}
    hist_v: dict[int, list[torch.Tensor]] = {}
    for sid, plen in prompt_lens.items():
        ks = [torch.randn(num_kv_heads, plen, head_dim, dtype=dtype) * 0.2 for _ in range(num_layers)]
        vs = [torch.randn(num_kv_heads, plen, head_dim, dtype=dtype) * 0.2 for _ in range(num_layers)]
        pool.prefill_sequence(sid, ks, vs)
        hist_k[sid] = [k.unsqueeze(0) for k in ks]  # [1, num_kv_heads, plen, hd]
        hist_v[sid] = [v.unsqueeze(0) for v in vs]
    pool.free_sequence(999)

    local_q = num_heads // world_size
    local_kv = (num_kv_heads // world_size) if num_kv_heads >= world_size else 1
    nodes, out_name = paged_mod.build_paged_tp_decode_graph_ops(
        num_layers=num_layers,
        batch_size=bucket_batch,
        seq_len=1,
        hidden_size=hidden,
        local_q_heads=local_q,
        local_kv_heads=local_kv,
        head_dim=head_dim,
        twoshot_threshold=64,  # bucket_batch * hidden = 128 > 64 -> exercises Two-Shot op 222!
    )

    cos = torch.randn(1, 1, 1, head_dim, dtype=dtype)
    sin = torch.randn(1, 1, 1, head_dim, dtype=dtype)

    per_rank_inputs: list[dict[str, torch.Tensor]] = []
    for r in range(world_size):
        b_map: dict[str, torch.Tensor] = {
            "hidden": torch.zeros((bucket_batch, hidden), dtype=dtype),
            "cos": cos,
            "sin": sin,
            "comm": torch.zeros(24, dtype=torch.int64),
            "final_norm": final_norm,
            "lm_head": lm_head,
        }
        for l_idx, layer in enumerate(layers):
            p = f"l{l_idx}"
            sharded = tp_mod.shard_tp_layer_weights(
                layer,
                rank=r,
                world_size=world_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
            for k, v in sharded.items():
                b_map[f"{p}_{k}"] = v
            b_map[f"{p}_kv_desc"] = pool.kv_descriptor(r, l_idx)
        per_rank_inputs.append(b_map)

    specs = {k: TensorSpec(tuple(v.shape), str(v.dtype).removeprefix("torch.")) for k, v in per_rank_inputs[0].items()}
    plan = graph_opt.prepare_plan(
        specs,
        nodes,
        outputs=(out_name,),
        optimize=True,
        reuse_workspace=True,
        layout_api=1,
        matmul_layout_api=6,
        rotary_api=1,
        scale_api=1,
    )
    assert 222 in plan.layout.words[::3]

    def _step_and_verify(active_sids: list[int]):
        active_n = len(active_sids)
        step_x = torch.randn(active_n, 1, hidden, dtype=dtype)
        for sid in active_sids:
            pool.append_tokens(sid, 1)
        pool.stage_batch_metadata(active_sids, bucket_batch_size=bucket_batch)

        padded = torch.zeros((bucket_batch, hidden), dtype=dtype)
        padded[:active_n].copy_(step_x.reshape(active_n, hidden))
        for r in range(world_size):
            per_rank_inputs[r]["hidden"].copy_(padded)

        rank_outs = _simulate_multi_rank_plan(plan, per_rank_inputs, kv_pool=pool)

        # Verify each active sequence against dense single-GPU reference AND update hist_k/hist_v!
        for row, sid in enumerate(active_sids):
            x_single = step_x[row : row + 1]  # [1, 1, hidden]
            prev_len = int(hist_k[sid][0].shape[2])
            ref_logits = tp_mod.reference_tp_decode_forward(
                x_single,
                layers,
                cos=cos,
                sin=sin,
                attn_mask=torch.zeros((1, 1, prev_len + 1), dtype=dtype),
                k_caches=hist_k[sid],
                v_caches=hist_v[sid],
                final_norm_weight=final_norm,
                lm_head_weight=lm_head,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                world_size=1,
            )
            # Also update hist_k/hist_v for the next decode step by reading back the newly appended token from pool!
            new_tot = pool.sequence_length(sid)
            last_pos = new_tot - 1
            phys = pool.sequence_blocks(sid)[last_pos // page_size]
            off = last_pos % page_size
            for l_idx in range(num_layers):
                full_new_k = []
                full_new_v = []
                if num_kv_heads >= world_size:
                    for r in range(world_size):
                        full_new_k.append(pool.k_pages[r][l_idx][phys, off])
                        full_new_v.append(pool.v_pages[r][l_idx][phys, off])
                else:
                    stride_r = world_size // num_kv_heads
                    for kv_i in range(num_kv_heads):
                        r = kv_i * stride_r
                        full_new_k.append(pool.k_pages[r][l_idx][phys, off])
                        full_new_v.append(pool.v_pages[r][l_idx][phys, off])
                k_tok = torch.cat(full_new_k, dim=0).unsqueeze(0).unsqueeze(2)  # [1, num_kv, 1, hd]
                v_tok = torch.cat(full_new_v, dim=0).unsqueeze(0).unsqueeze(2)
                hist_k[sid][l_idx] = torch.cat((hist_k[sid][l_idx], k_tok), dim=2)
                hist_v[sid][l_idx] = torch.cat((hist_v[sid][l_idx], v_tok), dim=2)

            for r in range(world_size):
                got = rank_outs[r][out_name].reshape(bucket_batch, 1, vocab)[row : row + 1]
                torch.testing.assert_close(got, ref_logits, rtol=1e-4, atol=1e-4)

    # Step 1: 2 active sequences inside bucket=4 (2 padded inactive rows!), growing 4->5 and 7->8!
    _step_and_verify([101, 202])
    # Step 2: 3 active sequences inside the SAME bucket=4 without rebuilding plan, growing 5->6, 8->9, 2->3!
    _step_and_verify([101, 202, 303])
    pool.close()


def test_commuted_rotary_fuses_all_operand_orders():
    inputs = {
        "x": TensorSpec((2, 4, 8), "bfloat16"),
        "cos": TensorSpec((1, 1, 8), "bfloat16"),
        "sin": TensorSpec((1, 1, 8), "bfloat16"),
    }
    # Commuted add AND commuted mul: `sin * cat(-x_hi, x_lo) + cos * x` -> `rotary_add` (201)
    nodes = [
        GraphOp("slice_copy", "lo", "x", scalar=2, shape=(2, 4, 4)),
        GraphOp("slice_copy", "hi", "x", scalar=2 + (4 << 3), shape=(2, 4, 4)),
        GraphOp("neg", "nhi", "hi"),
        GraphOp("cat", "rot", "nhi", "lo", scalar=2),
        GraphOp("mul_broadcast", "t_rot", "sin", "rot"),
        GraphOp("mul_broadcast", "t_dir", "cos", "x"),
        GraphOp("add", "out", "t_rot", "t_dir", scalar=1.0),
    ]
    plan = graph_opt.prepare_plan(
        inputs,
        nodes,
        outputs=("out",),
        optimize=True,
        reuse_workspace=True,
        layout_api=1,
        rotary_api=1,
    )
    assert [n.kind for n in plan.nodes] == ["rotary_add"]
    assert plan.nodes[0].left == "x"
    assert plan.nodes[0].right == "cos"
    assert plan.nodes[0].third == "sin"


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("use_fp8", [False, True])
def test_paged_tp_chunked_prefill_to_heterogeneous_decode_closed_loop(world_size, use_fp8):
    torch.manual_seed(31415)
    dtype = torch.float32
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8
    hidden = num_heads * head_dim
    inter = 64
    vocab = 32
    num_layers = 2
    page_size = 3
    max_seq = 32
    prefill_chunk = 4  # Prompts of lengths 7 (4 + 3 remainder!) and 5 (4 + 1 remainder!)
    decode_bucket = 2

    raw_layers = [
        tp_mod.TensorParallelLayerWeights(
            input_norm_weight=torch.randn(hidden, dtype=dtype) * 0.2 + 1.0,
            q_proj_weight=torch.randn(hidden, hidden, dtype=dtype) * 0.15,
            k_proj_weight=torch.randn(num_kv_heads * head_dim, hidden, dtype=dtype) * 0.15,
            v_proj_weight=torch.randn(num_kv_heads * head_dim, hidden, dtype=dtype) * 0.15,
            o_proj_weight=torch.randn(hidden, hidden, dtype=dtype) * 0.15,
            post_attention_norm_weight=torch.randn(hidden, dtype=dtype) * 0.2 + 1.0,
            gate_proj_weight=torch.randn(inter, hidden, dtype=dtype) * 0.15,
            up_proj_weight=torch.randn(inter, hidden, dtype=dtype) * 0.15,
            down_proj_weight=torch.randn(hidden, inter, dtype=dtype) * 0.15,
        )
        for _ in range(num_layers)
    ]
    layers = [
        tp_mod.quantize_tp_layer_weights_fp8(ly, block_size=(8, 8)) if use_fp8 else ly
        for ly in raw_layers
    ]
    # Build exact dequantized reference layers when testing FP8 so parity verifies the TP graph math!
    ref_layers = []
    for ly in layers:
        if not use_fp8:
            ref_layers.append(ly)
        else:
            def _deq(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
                br = w.shape[0] // s.shape[0]
                bc = w.shape[1] // s.shape[1]
                return (
                    w.float().reshape(s.shape[0], br, s.shape[1], bc)
                    * s.unsqueeze(1).unsqueeze(3)
                ).reshape(w.shape)

            ref_layers.append(
                tp_mod.TensorParallelLayerWeights(
                    input_norm_weight=ly.input_norm_weight,
                    q_proj_weight=_deq(ly.q_proj_weight, ly.q_proj_scale),
                    k_proj_weight=_deq(ly.k_proj_weight, ly.k_proj_scale),
                    v_proj_weight=_deq(ly.v_proj_weight, ly.v_proj_scale),
                    o_proj_weight=_deq(ly.o_proj_weight, ly.o_proj_scale),
                    post_attention_norm_weight=ly.post_attention_norm_weight,
                    gate_proj_weight=_deq(ly.gate_proj_weight, ly.gate_proj_scale),
                    up_proj_weight=_deq(ly.up_proj_weight, ly.up_proj_scale),
                    down_proj_weight=_deq(ly.down_proj_weight, ly.down_proj_scale),
                )
            )

    final_norm = torch.randn(hidden, dtype=dtype) * 0.2 + 1.0
    lm_head = torch.randn(vocab, hidden, dtype=dtype) * 0.15
    cos_sin = paged_mod.build_rope_cos_sin_cache(max_seq, head_dim, base=10000.0, dtype=dtype)

    pool = paged_mod.PagedKvPool(
        num_layers=num_layers,
        num_pages=24,
        page_size=page_size,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        max_batch_size=decode_bucket,
        max_seq_len=max_seq,
        devices=["cpu"] * world_size,
        dtype=dtype,
    )

    local_q = num_heads // world_size
    local_kv = (num_kv_heads // world_size) if num_kv_heads >= world_size else 1

    rank_weights: list[dict[str, torch.Tensor]] = []
    q_blocks: dict[str, int] = {}
    for r in range(world_size):
        w_map: dict[str, torch.Tensor] = {
            "cos_sin": cos_sin,
            "comm": torch.zeros(24, dtype=torch.int64),
            "final_norm": final_norm,
            "lm_head": lm_head,
        }
        for l_idx, ly in enumerate(layers):
            p = f"l{l_idx}"
            sharded = tp_mod.shard_tp_layer_weights(
                ly,
                rank=r,
                world_size=world_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
            )
            if r == 0 and l_idx == 0:
                q_blocks = paged_mod._detect_quantized_block_rows(sharded)
            for k, v in sharded.items():
                w_map[f"{p}_{k}"] = v
            w_map[f"{p}_kv_desc"] = pool.kv_descriptor(r, l_idx)
        rank_weights.append(w_map)

    if use_fp8:
        assert set(q_blocks) == {"q_w", "k_w", "v_w", "o_w", "gate_w", "up_w", "down_w"}

    def _build_plan(b_sz: int, s_sz: int):
        nodes, out_name = paged_mod.build_paged_tp_decode_graph_ops(
            num_layers=num_layers,
            batch_size=b_sz,
            seq_len=s_sz,
            hidden_size=hidden,
            local_q_heads=local_q,
            local_kv_heads=local_kv,
            head_dim=head_dim,
            use_paged_rotary=True,
            quantized_block_rows=q_blocks,
            compute_dtype="float32",
        )
        bindings = [
            {**rank_weights[r], "hidden": torch.zeros((b_sz * s_sz, hidden), dtype=dtype)}
            for r in range(world_size)
        ]
        specs = {
            k: TensorSpec(tuple(v.shape), str(v.dtype).removeprefix("torch."))
            for k, v in bindings[0].items()
        }
        plan = graph_opt.prepare_plan(
            specs,
            nodes,
            outputs=(out_name,),
            optimize=True,
            reuse_workspace=True,
            layout_api=1,
            matmul_layout_api=6,
            rotary_api=1,
            scale_api=1,
        )
        assert 225 in plan.layout.words[::3]  # paged_rotary active!
        if use_fp8:
            assert 218 in plan.layout.words[::3]  # block_scaled_cast active!
        return plan, bindings, out_name

    prefill_plan, prefill_bindings, prefill_out = _build_plan(1, prefill_chunk)
    decode_plan, decode_bindings, decode_out = _build_plan(decode_bucket, 1)

    # 1. Chunked prefill for two prompts of non-multiple lengths (7 = 4+3 and 5 = 4+1)!
    prompts = {11: torch.randn(7, hidden, dtype=dtype), 22: torch.randn(5, hidden, dtype=dtype)}
    prefill_last_logits: dict[int, torch.Tensor] = {}
    for sid, prompt in prompts.items():
        pool.allocate_sequence(sid, 0)
        plen = prompt.shape[0]
        off = 0
        chunks = []
        while off < plen:
            step = min(prefill_chunk, plen - off)
            pool.append_tokens(sid, step)
            pool.stage_batch_metadata([sid], bucket_batch_size=1, query_lens=[step])
            pad = torch.zeros((prefill_chunk, hidden), dtype=dtype)
            pad[:step].copy_(prompt[off : off + step])
            for r in range(world_size):
                prefill_bindings[r]["hidden"].copy_(pad)
            outs = _simulate_multi_rank_plan(prefill_plan, prefill_bindings, kv_pool=pool)
            chunks.append(outs[0][prefill_out][:step])
            off += step
        full_out = torch.cat(chunks, dim=0)
        prefill_last_logits[sid] = full_out[-1:]

        # Compare entire prefill trajectory against token-by-token dense reference!
        ref_k = [torch.zeros((1, num_kv_heads, 0, head_dim), dtype=dtype) for _ in range(num_layers)]
        ref_v = [torch.zeros((1, num_kv_heads, 0, head_dim), dtype=dtype) for _ in range(num_layers)]
        for pos in range(plen):
            c_pos = cos_sin[pos, :head_dim].reshape(1, 1, 1, head_dim)
            s_pos = cos_sin[pos, head_dim:].reshape(1, 1, 1, head_dim)
            ref_tok = tp_mod.reference_tp_decode_forward(
                prompt[pos : pos + 1].unsqueeze(0),
                ref_layers,
                cos=c_pos,
                sin=s_pos,
                attn_mask=torch.zeros((1, 1, pos + 1), dtype=dtype),
                k_caches=ref_k,
                v_caches=ref_v,
                final_norm_weight=final_norm,
                lm_head_weight=lm_head,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                world_size=1,
            )
            # Pull updated KV token from pool to advance reference KV history
            phys = pool.sequence_blocks(sid)[pos // page_size]
            poff = pos % page_size
            for l_idx in range(num_layers):
                parts_k = [pool.k_pages[r][l_idx][phys, poff] for r in range(world_size)] if num_kv_heads >= world_size else [pool.k_pages[0][l_idx][phys, poff], pool.k_pages[1][l_idx][phys, poff]]
                parts_v = [pool.v_pages[r][l_idx][phys, poff] for r in range(world_size)] if num_kv_heads >= world_size else [pool.v_pages[0][l_idx][phys, poff], pool.v_pages[1][l_idx][phys, poff]]
                ref_k[l_idx] = torch.cat((ref_k[l_idx], torch.cat(parts_k, dim=0).unsqueeze(0).unsqueeze(2)), dim=2)
                ref_v[l_idx] = torch.cat((ref_v[l_idx], torch.cat(parts_v, dim=0).unsqueeze(0).unsqueeze(2)), dim=2)
            torch.testing.assert_close(full_out[pos : pos + 1], ref_tok.squeeze(0), rtol=1e-4, atol=1e-4)

    # 2. Immediate heterogeneous-position batched decode step (`sid=11` at pos 7, `sid=22` at pos 5)!
    decode_x = torch.randn(2, 1, hidden, dtype=dtype)
    pool.append_tokens(11, 1)
    pool.append_tokens(22, 1)
    pool.stage_batch_metadata([11, 22], bucket_batch_size=decode_bucket)
    for r in range(world_size):
        decode_bindings[r]["hidden"].copy_(decode_x.reshape(2, hidden))
    dec_outs = _simulate_multi_rank_plan(decode_plan, decode_bindings, kv_pool=pool)

    for row, (sid, pos) in enumerate(((11, 7), (22, 5))):
        # Gather full historical KV (0..pos) from pool for exact single-seq reference
        ref_k_hist = []
        ref_v_hist = []
        for l_idx in range(num_layers):
            ks_t = []
            vs_t = []
            for p_i in range(pos):
                phys = pool.sequence_blocks(sid)[p_i // page_size]
                poff = p_i % page_size
                pk = [pool.k_pages[r][l_idx][phys, poff] for r in range(world_size)]
                pv = [pool.v_pages[r][l_idx][phys, poff] for r in range(world_size)]
                ks_t.append(torch.cat(pk, dim=0))
                vs_t.append(torch.cat(pv, dim=0))
            ref_k_hist.append(torch.stack(ks_t, dim=1).unsqueeze(0))
            ref_v_hist.append(torch.stack(vs_t, dim=1).unsqueeze(0))
        c_pos = cos_sin[pos, :head_dim].reshape(1, 1, 1, head_dim)
        s_pos = cos_sin[pos, head_dim:].reshape(1, 1, 1, head_dim)
        ref_dec = tp_mod.reference_tp_decode_forward(
            decode_x[row : row + 1],
            ref_layers,
            cos=c_pos,
            sin=s_pos,
            attn_mask=torch.zeros((1, 1, pos + 1), dtype=dtype),
            k_caches=ref_k_hist,
            v_caches=ref_v_hist,
            final_norm_weight=final_norm,
            lm_head_weight=lm_head,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            world_size=1,
        )
        for r in range(world_size):
            got = dec_outs[r][decode_out].reshape(decode_bucket, 1, vocab)[row : row + 1]
            torch.testing.assert_close(got, ref_dec, rtol=1e-4, atol=1e-4)

    pool.close()

