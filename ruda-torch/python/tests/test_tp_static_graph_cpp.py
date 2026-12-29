"""Real C++ extension multi-GPU StaticGraph and NativeTpRunner protocol tests (no GPU needed)."""

from __future__ import annotations

import ctypes as ct
import importlib
import importlib.util
import os
from pathlib import Path
import sys
import types

import pytest
import torch

_KEEP_ALIVE = []


@pytest.fixture(scope="module")
def multi_gpu_bridge():
    path = os.environ.get("RUDA_CPP_TEST_LIBRARY")
    if not path:
        raise RuntimeError("RUDA_CPP_TEST_LIBRARY must point to the compiled _C extension")
    spec = importlib.util.spec_from_file_location("_C", path)
    cpp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cpp)

    state = types.SimpleNamespace(
        current_dev=0,
        streams={0: 0, 1: 0},
        allocations={},
        graphs={},
        graph_calls=[],
        tp_channels={},
        tp_runners={},
        tp_runner_calls=[],
        next_id=1,
    )
    error = ct.create_string_buffer(b"explicit multi-GPU TP ABI test error")

    def cb(args, fn):
        f = ct.CFUNCTYPE(ct.c_int, *args)(fn)
        _KEEP_ALIVE.append(f)
        return f

    def alloc(size, handle, address):
        key = state.next_id
        state.next_id += 1
        buf = ct.create_string_buffer(max(1, size))
        state.allocations[key] = (state.current_dev, buf)
        handle[0] = key
        address[0] = ct.addressof(buf)
        return 0

    def free(handle):
        state.allocations.pop(handle, None)
        return 0

    def transfer(view_ptr, host_ptr, to_device):
        # Host-backed callback allocations share process memory; copy bytes faithfully.
        class Desc(ct.Structure):
            _fields_ = [
                ("allocation", ct.c_void_p),
                ("offset_bytes", ct.c_size_t),
                ("rank", ct.c_size_t),
                ("shape", ct.POINTER(ct.c_size_t)),
                ("strides", ct.POINTER(ct.c_size_t)),
                ("dtype", ct.c_uint32),
            ]

        d = ct.cast(view_ptr, ct.POINTER(Desc)).contents
        elem_sizes = {0: 4, 1: 2, 2: 2, 3: 1, 4: 8, 5: 4, 6: 2, 7: 1, 8: 1, 12: 1, 13: 1, 15: 1}
        count = 1
        for i in range(d.rank):
            count *= d.shape[i]
        nbytes = count * elem_sizes[d.dtype]
        _, buf = state.allocations[d.allocation]
        dev_addr = ct.addressof(buf) + d.offset_bytes
        if to_device:
            ct.memmove(dev_addr, host_ptr, nbytes)
        else:
            ct.memmove(host_ptr, dev_addr, nbytes)
        return 0

    def stream_fn(op, stream_id, obj, flags, result):
        dev = state.current_dev
        if op == 0:
            result[0] = state.streams[dev]
        elif op == 1:
            sid = state.next_id
            state.next_id += 1
            result[0] = sid
        elif op == 2:
            result[0] = state.streams[dev]
            state.streams[dev] = stream_id
        else:
            result[0] = 1 if op in (3, 7) else 0
        return 0

    def dev_runtime(op, device, arg, out):
        if op == 0:
            out[0] = 2  # Expose 2 logical RUDA GPUs: ruda:0 and ruda:1!
        elif op == 1:
            out[0] = state.current_dev
        elif op == 2:
            prev = state.current_dev
            state.current_dev = int(device)
            out[0] = prev
        elif op == 3:
            out[0] = int(device) + 2
        else:
            out[0] = 0
        return 0

    class StaticNode(ct.Structure):
        _fields_ = [("op", ct.c_uint32), ("a", ct.c_uint32), ("b", ct.c_uint32), ("scalar", ct.c_float)]

    def graph_fn(op, plan, desc, n, ns, count, inputs, flags, result):
        state.graph_calls.append((op, state.current_dev))
        if op == 0:
            gid = state.next_id
            state.next_id += 1
            state.graphs[gid] = {
                "device": state.current_dev,
                "nodes": [(ns[i].op, ns[i].a, ns[i].b, ns[i].scalar) for i in range(count)],
            }
            plan[0] = gid
            result[0] = max(0, count - 1)
        elif op == 4:
            state.graphs.pop(plan[0], None)
            plan[0] = None
        else:
            assert plan[0] in state.graphs
            result[0] = 1 if op in (3, 6) else 0
        return 0

    def tp_channel_fn(
        op, world, rank, devices, max_elems, num_slots, spin_limit, tickets_in, tickets_out, channels_io, words_out, status_out
    ):
        if op == 0:
            for r in range(world):
                cid = state.next_id
                state.next_id += 1
                state.tp_channels[cid] = (int(devices[r]), r, int(world))
                channels_io[r] = cid
                base = r * 24
                words_out[base + 0] = 0x5255444154504331
                words_out[base + 1] = world
                words_out[base + 2] = r
                words_out[base + 3] = max_elems
                words_out[base + 4] = num_slots
                words_out[base + 5] = spin_limit
                words_out[base + 6] = 0
                words_out[base + 7] = 1
            status_out[0] = 1
        elif op == 4:
            if channels_io[0]:
                state.tp_channels.pop(channels_io[0], None)
                channels_io[0] = None
        return 0

    def tp_runner_fn(op, runner, graphs, world):
        state.tp_runner_calls.append(op)
        if op == 0:
            rid = state.next_id
            state.next_id += 1
            state.tp_runners[rid] = [graphs[i] for i in range(world)]
            runner[0] = rid
        elif op in (1, 2, 3):
            assert runner[0] in state.tp_runners
        elif op == 4:
            state.tp_runners.pop(runner[0], None)
            runner[0] = None
        return 0

    vp = ct.c_void_p
    u32 = ct.c_uint32
    u64 = ct.c_uint64
    sz = ct.c_size_t
    base_cbs = [
        cb([sz, ct.POINTER(vp), ct.POINTER(u64)], alloc),
        cb([vp], free),
        ct.CFUNCTYPE(vp)(lambda: ct.addressof(error)),
        cb([u32, vp, vp, vp, ct.c_float], lambda *a: 0),
        cb([vp, vp, ct.c_bool], transfer),
        cb([], lambda: 0),
        cb([vp, u64], lambda *a: 0),
        cb([u32, vp, vp, vp, vp, sz], lambda *a: 0),
        cb([vp, vp, vp, vp, ct.c_float, ct.c_float], lambda *a: 0),
        cb([vp, vp, vp, vp, vp, vp, ct.c_float], lambda *a: 0),
        cb([vp, vp, vp, ct.c_float], lambda *a: 0),
        cb([u32, u64, u64, u32, ct.POINTER(u64)], stream_fn),
        cb([u32, ct.POINTER(vp), *([vp] * 12), ct.POINTER(u32), sz, ct.POINTER(u32), ct.c_float, ct.c_bool], lambda *a: 0),
    ]
    _KEEP_ALIVE.extend(base_cbs + [error, state, cpp])
    cpp.initialize([ct.cast(x, vp).value for x in base_cbs])
    torch.utils.rename_privateuse1_backend("ruda")

    dev_cb = cb([u32, u32, u64, ct.POINTER(u64)], dev_runtime)
    packed_cb = cb([u32], lambda *a: 0)
    graph_cb = cb([u32, ct.POINTER(vp), vp, sz, ct.POINTER(StaticNode), sz, sz, u32, ct.POINTER(u64)], graph_fn)
    chan_cb = cb(
        [
            u32,
            u32,
            u32,
            ct.POINTER(u32),
            sz,
            sz,
            u64,
            ct.POINTER(ct.c_uint8),
            ct.POINTER(ct.c_uint8),
            ct.POINTER(vp),
            ct.POINTER(u64),
            ct.POINTER(u64),
        ],
        tp_channel_fn,
    )
    run_cb = cb([u32, ct.POINTER(vp), ct.POINTER(vp), sz], tp_runner_fn)

    cpp.initialize_device_runtime(ct.cast(dev_cb, vp).value)
    cpp.initialize_eager_arithmetic(True)
    cpp.initialize_packed(ct.cast(packed_cb, vp).value)
    cpp.initialize_graph(ct.cast(graph_cb, vp).value)
    cpp.initialize_tp_graph(ct.cast(chan_cb, vp).value, ct.cast(run_cb, vp).value)

    pkg_name = "ruda_tp_cpp_test_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(Path(__file__).resolve().parents[1] / "ruda_torch")]
    pkg._C = cpp
    pkg._graph_available = True
    pkg._graph_tp_available = True
    pkg._graph_tp_twoshot_available = True
    pkg._graph_scale_available = True
    pkg._graph_paged_kv_available = True
    pkg._graph_paged_rotary_available = True
    pkg._graph_fp8_available = True
    pkg._graph_layout_available = True
    pkg._graph_index_available = True
    pkg._graph_matmul_layout_available = True
    pkg._graph_rotary_available = True
    pkg._graph_transform_available = True
    pkg._native = types.SimpleNamespace(ruda_torch_graph_matmul_layout_api_version=lambda: 6)
    sys.modules[pkg_name] = pkg

    torch._register_device_module(
        "ruda",
        types.SimpleNamespace(
            is_available=lambda: True,
            is_initialized=lambda: True,
            _lazy_init=lambda: None,
            current_device=cpp.current_device,
            device_count=cpp.device_count,
            _is_in_bad_fork=lambda: False,
        ),
    )
    graph_mod = importlib.import_module(pkg_name + "._graph")
    tp_mod = importlib.import_module(pkg_name + ".tp_static_graph")
    paged_mod = importlib.import_module(pkg_name + ".paged_tp_engine")
    return cpp, state, graph_mod, tp_mod, paged_mod


def test_static_graph_multi_gpu_scoping_and_mixed_device_rejection(multi_gpu_bridge):
    cpp, state, graph_mod, _, _ = multi_gpu_bridge
    assert cpp.device_count() == 2
    assert cpp.current_device() == 0

    # Build and replay a StaticGraph on ruda:1 while thread current_device remains ruda:0!
    x1 = torch.empty((2, 8), dtype=torch.float32, device="ruda:1")
    r1 = torch.empty((2, 8), dtype=torch.float32, device="ruda:1")
    with graph_mod.StaticGraph(
        {"x": x1, "r": r1},
        [graph_mod.GraphOp.add("y", "x", "r")],
    ) as g1:
        assert g1.info["device"] == "ruda:1"
        assert cpp.current_device() == 0
        out = g1.replay()
        assert out["y"].device == torch.device("ruda:1")
        assert state.graph_calls[-1] == (1, 1)

    # Reject mixed ruda:0 + ruda:1 inputs in one single-GPU StaticGraph.
    x0 = torch.empty((2, 8), dtype=torch.float32, device="ruda:0")
    with pytest.raises(ValueError, match="same RUDA device"):
        graph_mod.StaticGraph({"x": x0, "r": r1}, [graph_mod.GraphOp.add("y", "x", "r")])


def test_multi_device_tp_decode_graph_builds_and_replays_across_two_gpus(multi_gpu_bridge):
    _, state, _, tp_mod, _ = multi_gpu_bridge
    hidden = 16
    inter = 32
    layer = tp_mod.TensorParallelLayerWeights(
        input_norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
        q_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
        k_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
        v_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
        o_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
        post_attention_norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
        gate_proj_weight=torch.ones(inter, hidden, dtype=torch.bfloat16),
        up_proj_weight=torch.ones(inter, hidden, dtype=torch.bfloat16),
        down_proj_weight=torch.ones(hidden, inter, dtype=torch.bfloat16),
    )
    final_norm = torch.ones(hidden, dtype=torch.bfloat16)
    lm_head = torch.ones(24, hidden, dtype=torch.bfloat16)

    before_runners = len(state.tp_runners)
    with tp_mod.TensorParallelDecodeGraph(
        [layer],
        num_heads=2,
        num_kv_heads=2,
        head_dim=8,
        batch_size=1,
        seq_len=1,
        cache_len=4,
        final_norm_weight=final_norm,
        lm_head_weight=lm_head,
        devices=[0, 1],
    ) as engine:
        assert engine.info["world_size"] == 2
        assert engine.info["devices"] == ("ruda:0", "ruda:1")
        assert engine.info["native_parallel_runner"] is True
        assert engine.info["p2p_direct"] is True
        assert len(state.tp_runners) == before_runners + 1

        logits = engine.step(
            torch.zeros((1, 1, hidden), dtype=torch.bfloat16),
            k_caches=[torch.zeros((1, 2, 4, 8), dtype=torch.bfloat16)],
            v_caches=[torch.zeros((1, 2, 4, 8), dtype=torch.bfloat16)],
        )
        assert logits.shape == (1, 1, 24)
        assert logits.device == torch.device("ruda:0")
        for g_info in state.graphs.values():
            assert any(node_op == 220 for node_op, _, _, _ in g_info["nodes"])
        engine.synchronize()
        assert 1 in state.tp_runner_calls
        assert 3 in state.tp_runner_calls

    assert len(state.tp_runners) == before_runners
    assert len(state.tp_channels) == 0


def test_bucketing_paged_tp_engine_32_layers_shared_arena_and_async_overlap(multi_gpu_bridge):
    cpp, state, _, tp_mod, paged_mod = multi_gpu_bridge
    assert cpp.graph_tp_api_version == 2
    assert cpp.graph_scale_api_version == 1
    assert cpp.graph_paged_kv_api_version == 2

    # 32 Transformer layers -> > 600 native graph nodes per bucket, proving C++ 4096-node scaling!
    hidden = 16
    inter = 32
    num_layers = 32
    layers = [
        tp_mod.TensorParallelLayerWeights(
            input_norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
            q_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            k_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            v_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            o_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            post_attention_norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
            gate_proj_weight=torch.ones(inter, hidden, dtype=torch.bfloat16),
            up_proj_weight=torch.ones(inter, hidden, dtype=torch.bfloat16),
            down_proj_weight=torch.ones(hidden, inter, dtype=torch.bfloat16),
        )
        for _ in range(num_layers)
    ]
    final_norm = torch.ones(hidden, dtype=torch.bfloat16)
    lm_head = torch.ones(24, hidden, dtype=torch.bfloat16)

    before_runners = len(state.tp_runners)
    with paged_mod.BucketingPagedTpDecodeEngine(
        layers,
        num_heads=2,
        num_kv_heads=2,
        head_dim=8,
        batch_buckets=(1, 2, 4),
        seq_len=1,
        num_pages=32,
        page_size=4,
        max_seq_len=64,
        final_norm_weight=final_norm,
        lm_head_weight=lm_head,
        devices=[0, 1],
        twoshot_threshold=32,  # B=1,2 (16,32 elems) -> oneshot (220); B=4 (64 elems) -> twoshot (222)!
    ) as engine:
        info = engine.info
        assert info["world_size"] == 2
        assert info["buckets"] == (1, 2, 4)
        assert info["bucket_allreduce_modes"] == {1: "oneshot", 2: "oneshot", 4: "twoshot"}
        assert info["nodes_per_bucket"][4] > 600
        # Both ruda:0 and ruda:1 share a fixed slab pool across all 3 buckets!
        assert len(info["shared_workspace_bytes_per_rank"]) == 2
        assert info["shared_workspace_bytes_per_rank"][0] == info["shared_workspace_bytes_per_rank"][1]
        assert info["shared_workspace_bytes_per_rank"][0] > 0

        # Verify C++ StaticGraphBridge accepted op 220 (One-Shot), op 222 (Two-Shot), op 223, and op 224!
        all_captured_ops = {op for g in state.graphs.values() for op, _, _, _ in g["nodes"]}
        assert {220, 222, 223, 224}.issubset(all_captured_ops)

        # Allocate 3 sequences and exercise async overlap submit_step() -> wait() across dynamic batch sizes!
        engine.kv_pool.allocate_sequence(10, initial_tokens=3)
        engine.kv_pool.allocate_sequence(20, initial_tokens=5)
        engine.kv_pool.allocate_sequence(30, initial_tokens=1)

        # B=1 -> selects bucket 1
        pending1 = engine.submit_step(torch.zeros((1, 1, hidden), dtype=torch.bfloat16), [10])
        assert pending1.bucket_batch_size == 1
        out1 = pending1.wait()
        assert out1.shape == (1, 1, 24) and out1.device == torch.device("ruda:0")

        # B=3 -> selects bucket 4 (zero-padding row 3 with seq_len=0!)
        pending3 = engine.submit_step(torch.zeros((3, 1, hidden), dtype=torch.bfloat16), [10, 20, 30])
        assert pending3.bucket_batch_size == 4 and pending3.active_batch == 3
        out3 = pending3.wait()
        assert out3.shape == (3, 1, 24) and out3.device == torch.device("ruda:0")

        assert engine.kv_pool.sequence_length(10) == 5
        assert engine.kv_pool.sequence_length(20) == 6
        assert engine.kv_pool.sequence_length(30) == 2

    assert len(state.tp_runners) == before_runners
    assert len(state.tp_channels) == 0


def test_paged_tp_inference_engine_chunked_prefill_paged_rotary_and_fp8_cpp_protocol(multi_gpu_bridge):
    _, state, _, tp_mod, paged_mod = multi_gpu_bridge
    hidden = 16
    inter = 32
    raw_layers = [
        tp_mod.TensorParallelLayerWeights(
            input_norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
            q_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            k_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            v_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            o_proj_weight=torch.ones(hidden, hidden, dtype=torch.bfloat16),
            post_attention_norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
            gate_proj_weight=torch.ones(inter, hidden, dtype=torch.bfloat16),
            up_proj_weight=torch.ones(inter, hidden, dtype=torch.bfloat16),
            down_proj_weight=torch.ones(hidden, inter, dtype=torch.bfloat16),
        )
        for _ in range(2)
    ]
    fp8_layers = [tp_mod.quantize_tp_layer_weights_fp8(ly, block_size=(8, 8)) for ly in raw_layers]
    final_norm = torch.ones(hidden, dtype=torch.bfloat16)
    lm_head = torch.ones(24, hidden, dtype=torch.bfloat16)

    state.graphs.clear()
    with paged_mod.PagedTpInferenceEngine(
        fp8_layers,
        num_heads=2,
        num_kv_heads=2,
        head_dim=8,
        batch_buckets=(1, 2),
        prefill_chunk_buckets=(4, 8),
        num_pages=32,
        page_size=4,
        max_seq_len=64,
        rope_base=10000.0,
        final_norm_weight=final_norm,
        lm_head_weight=lm_head,
        devices=[0, 1],
    ) as engine:
        info = engine.info
        assert info["use_paged_rotary"] is True
        assert info["prefill_chunk_buckets"] == (4, 8)
        assert set(info["quantized_projections"]) == {
            "q_w",
            "k_w",
            "v_w",
            "o_w",
            "gate_w",
            "up_w",
            "down_w",
        }
        all_ops = {op for g in state.graphs.values() for op, _, _, _ in g["nodes"]}
        # C++ StaticGraphBridge validated block_scaled_cast (218), paged_kv_write (223),
        # paged_decode_attention (224), AND paged_rotary (225) across ruda:0 and ruda:1!
        assert {218, 223, 224, 225}.issubset(all_ops)

        # Chunked prefill of length 11 (8 + 3) and 3-chunk length 19 (8 + 8 + 3) with return_all_tokens=True!
        p1 = engine.prefill(torch.zeros((11, hidden), dtype=torch.bfloat16), seq_id=100)
        p2 = engine.prefill(torch.zeros((19, hidden), dtype=torch.bfloat16), seq_id=200, return_all_tokens=True)
        assert p1.shape == (1, 24)
        assert p2.shape == (19, 24)
        assert engine.kv_pool.sequence_length(100) == 11
        assert engine.kv_pool.sequence_length(200) == 19

        # Seamless transition into batched heterogeneous-length TP decode!
        dec = engine.step(torch.zeros((2, 1, hidden), dtype=torch.bfloat16), [100, 200])
        assert dec.shape == (2, 1, 24)
        assert engine.kv_pool.sequence_length(100) == 12
        assert engine.kv_pool.sequence_length(200) == 20

