# Ascend NPU Compiler, CANN Runtime & LLM Inference

[Documentation](README.md) · [Compiler guide](compiler-guide.md) · [rust-ascend repository](https://github.com/shuqi2077/rust-ascend) · [中文](../zh/ascend-guide.md)

RUDA provides a complete pure-Rust compilation, training, and LLM inference stack for Huawei Ascend NPUs (**`Ascend 910B1..B4` (`dav-c220`), `Ascend 310P3` (`dav-m200`), and `Ascend 950DT` (`dav-c310`)**), spanning the full-stack [`rust-ascend` v0.4.0](https://github.com/shuqi2077/rust-ascend) ecosystem, the `ruda-torch-ascend` PyTorch backend plugin, zero-copy `torch_npu` / DLPack interop, and the in-tree `ruda-compiler/ascend` CCE code generator.

---

## 1. Architecture & execution layers

| Layer | Crate / Package | Capabilities |
| --- | --- | --- |
| **Full-Stack Ascend Runtime & LLM Engine** | [`rust-ascend` v0.4.0](https://github.com/shuqi2077/rust-ascend) | Auto-detects `910B1..B4`, `310P3`, and `950DT` via `aclrtGetSocName()`, persistent disk binary cache (`~/.cache/rust-ascend`), `Autodiff<RudaAscend>`, hardware-fused `"BNSD"` FlashAttention, Paged KV-Cache, and `INT4`/`INT8`/`W8A8` Qwen3 & Llama SafeTensors inference |
| **PyTorch & `torch_npu` Interop** | `ruda-torch-ascend` (`ruda-torch/plugins/ascend`) & `rust_ascend::interop` | Runs `ruda:0` PyTorch workloads on Ascend via `RUDA_TORCH_BACKEND=ascend`, exports/imports zero-copy **DLPack v1.0**, or attaches zero-copy into an active `torch_npu` process (`AscendRuntime::attach_external`) |
| **Distributed HCCL Collectives** | `rust_ascend::distributed` (`HcclCommunicator`) | Zero-host-staging native NPU `HCCL` (`all_reduce`, `all_gather`, `reduce_scatter`, `broadcast`) with differentiable autograd collectives and `Fp32MasterOptimizer` mixed-precision training |
| **Shared Kernel IR → CCE Compiler** | `ruda-compiler/ascend` & `rust-ascend-compiler` | Lowers RUDA `KernelDefinition` IR to Ascend C / CCE across **Vector Map**, **32-Lane Row**, and **SIMT** (`950DT`), plus native Rust-authored **BF16 Cube GEMM** (`ruda-ascend-kernels`) |

```text
#[ruda] Kernel IR / RUDA Tensor / PyTorch (ruda:0)
        │
        ├──► AscendCompiler (Vector Map · 32-Lane Row · SIMT · BF16 Cube)
        │         └──► CANN Bisheng + ld.lld ──► Persistent ELF Cache (~/.cache/rust-ascend)
        │
        └──► RudaAscend / ACLNN / Fused FlashAttention / PagedKvPool / Native HCCL
                  └──► Ascend 910B1..B4 · Ascend 310P3 · Ascend 950DT
```

---

## 2. Turnkey LLM inference, FlashAttention & HCCL (`rust-ascend` v0.4.0)

Add [`rust-ascend`](https://github.com/shuqi2077/rust-ascend) (aligned with **RUDA v0.4.0**) to your `Cargo.toml` for end-to-end NPU training, quantized LLM serving, and `torch_npu` interoperability:

```toml
[dependencies]
rust-ascend = { git = "https://github.com/shuqi2077/rust-ascend.git", tag = "v0.4.0" }
```

### Run quantized Qwen3 / Llama SafeTensors on 910B / 310P / 950DT (Zero Python required)

```bash
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
  cargo run --locked --release --example qwen3_ascend_generate -- \
    --model /path/to/Qwen3-8B \
    --quant int4 \
    --tokens 1,151644,872,198,9707,151645,198,151644,77091,198 \
    --max-new-tokens 64
```

Supported quantization modes: `--quant none` (native BF16), `int8` (W8A16), `int8-g128`, `int4` (packed 2-per-byte W4A16, 4× weight compression), and `w8a8` (`aclnnQuantMatmulV4`). `PagedKvPool` provides physical block allocation with $O(1)$ Copy-on-Write prefix sharing (`fork_sequence`).

### Autodiff tensors & zero-copy `torch_npu` attachment

- **Native RUDA Autodiff on NPU:** Use `Tensor::<Autodiff<RudaAscend>, D>` to run standard RUDA `Embedding`, `Linear`, `LoRA`, `RMSNorm`, `LayerNorm`, `RoPE`, fused `"BNSD"` `flash_attention` (`aclnnFlashAttentionScore` + backward `Grad`, or device-resident tiled online-softmax for `F32` / sliding windows), and `DataParallel<Autodiff<RudaAscend>, HcclCommunicator>`.
- **Zero-copy `torch_npu` / PyTorch interop:** Call `AscendRuntime::attach_external(AttachOptions::current_context(0))` (or select `RUDA_TORCH_BACKEND=ascend` with `ruda-torch-ascend`) to reuse an active `torch.npu.current_stream()` and `tensor.data_ptr()` without re-initializing ACL or copying buffers through host RAM.

---

## 3. Low-level in-tree CCE emission & `CannProgram` execution

Inside the `RUDA` monorepo itself, `ruda-compiler` (`--features ascend`) and `ruda-driver/cann` expose the deterministic Common-IR → CCE emitter and contract loader (`Ascend950DT` / `dav-c310` baseline in-tree).

### Emit CCE source and contract without an NPU

From the `RUDA` repository root (no CANN SDK required for host emission):

```bash
cargo run --locked -p ruda-compiler --no-default-features --features ascend --example ascend_ir -- --op mul --elements 1024 --out ./ascend-mul-ir
```

This generates `kernel.asc` (CCE source), `kernel.contract` (target, entry point, binding byte lengths, launch geometry), and `kernel.common-ir.txt`.

### Build a loadable native `.ruda` artifact with CANN Bisheng

On a Linux host with the CANN toolkit installed:

```bash
# Contiguous FP32 map program (copy, add, mul, silu, silu_mul, silu_backward, silu_mul_backward)
python3 tools/ascend/build_common_ir.py --toolkit "$ASCEND_HOME_PATH" --op mul --elements 1024 --out ./ascend-mul-1024

# 32-lane row reduction / normalization program (row_sum, row_mean, row_max, softmax, log_softmax, rms_norm + backwards)
python3 tools/ascend/build_common_ir.py --toolkit "$ASCEND_HOME_PATH" --op rms_norm --elements 12288 --row-width 4096 --epsilon 0.00001 --out ./ascend-rms
```

Pass `--emit-only` when you only want to inspect generated CCE C++ source without running `bisheng` / `ld.lld`.

### Load and run via `CannSession` & `CannProgram`

- **Standalone process:** `CannSession::open_exclusive` (or `open_exclusive_libraries` for split CANN 9 libraries `libnnopbase.so`, `libopapi_math.so`, `libopapi_nn.so`) owns the ACL device/context/stream lifecycle.
- **Borrowed context (`torch_npu` coexistence):** `CannSession::attach` / `attach_libraries` borrows an existing initialized ACL context and stream.
- **Contract verification:** `CannProgram::load` validates generated-source digests, object digests, binding byte sizes, and UB budget constraints (up to 128 KiB, `ExecutionMode::Checked`, 64-bit addresses) before device execution.

---

## 4. Source and API entry points

- **Full-stack Ascend runtime, LLM engine & HCCL:** [`shuqi2077/rust-ascend`](https://github.com/shuqi2077/rust-ascend) and [`ruda-torch/plugins/ascend`](../../ruda-torch/plugins/ascend).
- **In-tree compiler & lowering:** [`ruda-compiler/src/ascend/mod.rs`](../../ruda-compiler/src/ascend/mod.rs), [map programs](../../ruda-compiler/src/ascend/programs.rs), and [32-lane row programs](../../ruda-compiler/src/ascend/row_programs.rs).
- **Artifact builders:** [`tools/ascend/build_common_ir.py`](../../tools/ascend/build_common_ir.py) and [`ruda-compiler/examples/ascend_ir.rs`](../../ruda-compiler/examples/ascend_ir.rs).
- **Native BF16 matrix & CANN driver:** [`ruda-ascend-kernels`](../../ruda-ascend-kernels) and [`ruBLAS/src/cann.rs`](../../ruBLAS/src/cann.rs).
