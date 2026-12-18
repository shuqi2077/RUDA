"""Host tests for TP StaticGraph layout planning, workspace reuse, sharding, and multi-rank parity."""

from __future__ import annotations

import importlib
from pathlib import Path
import sys
import types

import pytest
import torch

if getattr(torch._C, "_get_privateuse1_backend_name", lambda: "")() != "ruda":
    torch.utils.rename_privateuse1_backend("ruda")

NAME = "ruda_tp_static_graph_host_pkg"
package = types.ModuleType(NAME)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "ruda_torch")]
package._graph_available = True
package._graph_tp_available = True
sys.modules[NAME] = package

graph_spec = importlib.import_module(NAME + "._graph_spec")
graph_opt = importlib.import_module(NAME + "._graph_opt")
tp_mod = importlib.import_module(NAME + ".tp_static_graph")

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
) -> list[dict[str, torch.Tensor]]:
    """Execute an optimized/workspace-reused ExecutionPlan in lockstep across W simulated TP ranks."""
    world = len(per_rank_inputs)
    layout = plan.layout
    buffers: list[list[torch.Tensor]] = []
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

        if op in (219, 220):
            # Synchronized lockstep reduction across all W ranks in FP32, matching tp_oneshot_allreduce_kernel.
            acc = sum(buffers[r][a_idx].float() for r in range(world))
            for r in range(world):
                reduced = acc.to(target_dtype)
                if op == 220:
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
