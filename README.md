# Ruda — Full-Stack Rust GPU Computing & Native PyTorch Backend

![Rust](https://img.shields.io/badge/Rust-2024_Edition-orange?logo=rust&logoColor=white)
[![Release](https://img.shields.io/github/v/release/shuqi2077/RUDA?color=brightgreen)](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb)
[![License: Apache-2.0 (No-Claude)](https://img.shields.io/badge/License-Apache--2.0_(No--Claude)-blue.svg)](https://github.com/shuqi2077/RUDA/blob/main/LICENSE)
![Language](https://img.shields.io/github/languages/top/shuqi2077/RUDA)
![Last commit](https://img.shields.io/github/last-commit/shuqi2077/RUDA?display_timestamp=committer)

**[Website](https://shuqi2077.github.io/RUDA/) · [Documentation](https://shuqi2077.github.io/RUDA/en/docs/index/) · [Releases & Prebuilt Wheels](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0)**

[Full-stack API index](docs/en/api-reference.md) · [Tensor recipes](docs/en/tensor-recipes.md) · [Backend composition](docs/en/backend-composition.md) · [Data and storage](docs/en/data-and-storage.md) · [中文文档](docs/zh/README.md)

**English** | [简体中文](https://github.com/shuqi2077/RUDA/blob/main/docs/zh/project.md) | [日本語](https://github.com/shuqi2077/RUDA/blob/main/docs/ja/project.md) | [Deutsch](https://github.com/shuqi2077/RUDA/blob/main/docs/de/project.md) | [Русский](https://github.com/shuqi2077/RUDA/blob/main/docs/ru/project.md)

**Ruda** is a full-stack Rust GPU computing ecosystem: write device kernels in Rust, compile directly to **NVIDIA PTX** (no `nvcc` required), **AMD HIP**, **WGPU/SPIR-V**, **Apple Metal**, **Host CPU**, or **Ascend CCE**, and run high-throughput domain libraries (`ruBLAS`, `ruDNN`, `ruFFT`, `ruSPARSE`, `ruSOLVER`, `ruCCL`, `ruLLM`) natively in Rust or inside PyTorch via `device="ruda:0"`.

---

## Why RUDA?

| Capability | What RUDA Ships Today |
| --- | --- |
| **Zero-`nvcc` Direct PTX Compiler** | Lowers Rust kernel IR straight to PTX 8.0+ — including **Hopper SM90 `wgmma`**, **Blackwell SM100 `tcgen05`** warp-specialized GEMM pipelines, FP8 MMA, async copy groups, exact U32/U64 constant div/rem, and persistent on-disk PTX caching — while retaining optional NVRTC C++ lowering. |
| **Native PyTorch Backend (`ruda:0..N`)** | Registers a `torch.cuda`-free `PrivateUse1` backend (`ruda_torch`) with multi-GPU stream `CachingAllocator`, **4096-node `StaticGraph`** (`CudaGraph`-backed) with Two-Shot TP AllReduce, `ruda_torch.compile` (AOTAutograd/TorchDynamo), and 1-line `ruda_torch.transfer_to_ruda()` redirection for existing `.cuda()` scripts. |
| **LLM Inference & FlashInfer Stack** | Native Rust Paged GQA/MLA attention, Split-KV warp-shuffle decode, sliding-window Flash prefill, bucketing Paged-KV Tensor-Parallel engine, DashMoE grouped FP8/BF16 GEMMs, INT2–INT8 GPTQ/GGUF & FP4/FP8 quantization, and `ruLLM` OpenAI-compatible serving (Qwen2 / Qwen3.5 / Qwen4 GGUF). |
| **Differentiable Scientific Computing** | `ruSOLVER` (real/complex LU, Cholesky, Householder QR, SVD, sparse LU, distributed CG, analytic autograd pullbacks) and `ruINTEGRATE` (quadrature, RK45, stiff BDF1, event location), bridged to both Rust `ruda-autodiff` and `torch.linalg` / `torch.fft`. |
| **Audited Safe-Rust Encapsulation** | Workspace-wide `unsafe_code = "forbid"` outside low-level driver/DSL crates, with overflow-checked strided byte spans, vector alignments, and backing-allocation validation across kernel launch boundaries. |

---

## At a Glance: Rust GPU Kernels & Native PyTorch

**1. Write a portable GPU kernel in pure Rust (`#[ruda(launch)]` → Direct PTX / HIP / WGPU):**

```rust
use ruda::prelude::*;

#[ruda(launch)]
fn saxpy(a: f32, x: &Array<f32>, y: &Array<f32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = a * x[ABSOLUTE_POS] + y[ABSOLUTE_POS];
    }
}
```

**2. Or run PyTorch models, `torch.compile`, and `.cuda()` scripts directly on `ruda:0`:**

```python
import torch
import ruda_torch

# Native ruda:0 execution + AOTAutograd / StaticGraph compilation
x = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
w = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
y = torch.mm(x, w)

# Optional: transparently redirect unmodified `.cuda()` Hugging Face models to RUDA
with ruda_torch.cuda_compat():
    z = torch.randn(4, 4).cuda()  # allocated on ruda:0
```

---

## Quick Start

### Option A: 60-Second Prebuilt `ruda-torch` Wheels (No Rust or C++ Build)

[RUDA v0.4.0](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0) provides prebuilt **CPython 3.13** wheels bundling the Python package, C++ extension, and release-optimized Rust native library (**ABI 10**), or try it immediately in your browser via **[Open in Colab](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb)**:

```sh
# Linux x86_64 (Ubuntu 24.04, CPython 3.13, PyTorch 2.10.0+cu126)
export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
python -m pip install 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-linux_x86_64.whl --no-deps
```

```powershell
# Windows x86_64 (CPython 3.13, PyTorch 2.13.0+cu130)
$env:RUDA_CUDA_COMPILER = 'ptx'; $env:RUDA_PTX_VERSION = '8.0'
python -m pip install 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-win_amd64.whl --no-deps
```

See [release installation & SHA-256 verification](ruda-torch/README.md#release-wheels) and [Linux/Colab precompiled bundles](ruda-torch/README.md#linuxcolab-precompiled-bundle) for compatibility details.

### Option B: Use Published Rust Crates

```sh
cargo add ruda --features cuda,direct-ptx
```

Or depend directly on the [CUDA driver backend](https://crates.io/crates/ruda-driver-cuda) in your `Cargo.toml`:

```toml
[dependencies]
ruda = { version = "0.1", features = ["cuda", "direct-ptx"] }
ruda-driver-cuda = { version = "0.4", features = ["direct-ptx"] }
```

### Option C: Build & Run from Source

Requires Git, Rust/Cargo, a linker toolchain, and an NVIDIA GPU + driver (see [environment setup](https://github.com/shuqi2077/RUDA/blob/main/docs/en/getting-started.md)):

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA

# Select the direct Rust -> PTX compiler (no nvcc needed; pick a PTX version your driver supports)
export RUDA_CUDA_COMPILER=ptx
export RUDA_PTX_VERSION=8.0   # PowerShell: $env:RUDA_CUDA_COMPILER='ptx'; $env:RUDA_PTX_VERSION='8.0'

# 1. Run a Direct-PTX GPU kernel & inspect compilation-cache hits
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime

# 2. Local LLM generation with ruLLM (Qwen3.5 / Qwen4 GGUF; see docs/en/model-inference.md)
cargo run --release --locked -p ruda-llm --features nvidia-ptx --example qwen35_generate -- ./models/qwen35 "The capital of France is" 8 1

# 3. Build the native PyTorch backend from source against your local Python / PyTorch
cargo build --release --locked -p ruda-torch-native
python -m pip install --no-build-isolation --no-deps -e ./ruda-torch/python
```

---

## Reproducible Benchmarks & PTX Verification

All performance and codegen claims in RUDA are backed by reproducible in-tree suites and `ptxas` assembly checks:

```sh
# Export and inspect 24 Hopper (sm_90a) & Blackwell (sm_100a) async GEMM PTX kernels
cargo run --locked -p ruDNN --example gemm-ptx-export --features ptx-export -- ./target/gemm-ptx

# Host & device operator microbenchmarks (Top-K, integer GEMM, token sampling, attention)
cargo run --release --locked -p ruPRIM-host --example topk_bench
cargo run --release --locked -p rublas-host --example integer_matmul_bench
cargo run --release --locked -p ruda-llm --example sampling_bench

# Native PyTorch StaticGraph fusion, workspace-reuse & latency benchmark on GPU
python ruda-torch/tools/validate_static_graph.py --build --benchmark --output ./target/static-graph-bench
```

---

## Stack Organization

One repository, multiple crates with clearly defined responsibilities across layers:

| Layer | Components |
| --- | --- |
| Shared contracts | `ruda-core` |
| Compilation and kernels | `ruda-compiler` (Direct PTX, C++/NVRTC, SPIR-V, MLIR, Ascend CCE), `ruda-kernel`, `ruda-triton` |
| Runtime and driver backends | `ruda`, `ruda-driver-cuda`, `ruda-driver-hip`, `ruda-driver-wgpu`, `ruda-driver-cpu`, `ruda-driver-metal`, `ruda-driver-cann` |
| Domain libraries | [ruBLAS](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rublas.md), [ruDNN](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rudnn.md), [ruPRIM](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/ruprim.md), [ruFFT](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rufft.md), [ruRAND](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rurand.md), [ruSPARSE](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rusparse.md) |
| Numerical science | [ruSOLVER](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rusolver.md), [ruINTEGRATE](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/ruintegrate.md) |
| Collective communication | [ruCCL](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/ruccl.md), `ruda-communication` |
| Tensors and frameworks | `ruda-tensor*`, `ruda-autodiff`, `ruda-fusion` |
| PyTorch integration | `ruda-torch-native` (Rust), `ruda_torch` (Python, multi-GPU `ruda:0..N`) |
| Models, serving, and data | `ruLLM` (`ruda-llm`), `ruda-model`, `ruda-nn`, `ruda-optim`, `ruda-onnx`, `ruda-store`, `ruda-dataset` |

## Native GPU Inference & Training Capabilities

- **Operators:** Native PyTorch matrix operations use `ruBLAS`. Storage-aware FP16/BF16 Tensor Core paths, fused last-axis LayerNorm/RMSNorm (widths 512–16384), and warp-parallel Softmax/reductions eliminate intermediate allocations and extra kernel launches.
- **Scientific operations:** FP32/FP64 and complex GEMM, fused and grouped GEMM, real triangular solves, `torch.linalg` factorizations/solves, and 1D/2D/nD `torch.fft` dispatch directly to native GPU libraries. See [scientific API contracts](docs/en/native-pytorch-api.md#scientific-operations).
- **Paged GQA, MLA & TP Engine:** Public `ruDNN` kernels read physical KV pages directly for variable-length prefill/decode, including Split-KV (`splits=1..32`), sliding-window Flash prefill, copy-on-write shared prefix protection, atomic or deterministic `backward_strategy="ordered"` history gradients, and multi-GPU Paged-KV Tensor-Parallel execution.
- **MoE & Packed Quantization:** Device-offset grouped sigmoid routing, DashMoE grouped FP8/BF16 projections with first-order router/expert autograd, [packed quantization](docs/en/native-pytorch-api.md#packed-quantization-and-checkpoint-import) (INT2/3/4/5/6/8, FP4/FP8 Linear & Embedding, GPTQ v1/v2, GGUF, affine QAT), and [quantized KV attention](docs/en/native-pytorch-api.md#quantized-kv-attention). An [A100-SXM4-40GB tuning archive](docs/en/stack-autotuning.md#distributed-a100-tables) is also included under strict cache-identity validation.
- **Rust Mixed-Precision & Distributed Training:** `Fp32MasterOptimizer`, `TrainingRecord::capture_with_dtypes`, `DataParallel`, and differentiable collectives (`ruda_autodiff::collective`), with shared collective contracts bridging to [rust-ascend](https://github.com/shuqi2077/rust-ascend) for native NPU HCCL. See [Training and saving state](docs/en/training.md).
- **Numerical Science (`ruSOLVER` & `ruINTEGRATE`):** Host real/complex factorizations, SVD, sparse LU, row-partitioned CG with analytic pullbacks; GPU batched solvers and blocked FP32/FP64 LU/Cholesky/QR/eigen/SVD; host quadrature, RK45, stiff BDF1, and event location. See [Extended scope](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/science-extended.md).

## Explore and Contribute

- [Ruda documentation](https://github.com/shuqi2077/RUDA/blob/main/docs/en/README.md): Quickstart, programming guides, PTX compiler internals, API references, and compute library manuals.
- [LoRA and NF4 fine-tuning](docs/en/finetuning.md): Supervise causal training, export adapters, and resume checkpoints ([中文](docs/zh/finetuning.md)).
- [Contributing guide](https://github.com/shuqi2077/RUDA/blob/main/CONTRIBUTING.md): Contribute to operators, compilers, runtimes, and frameworks.

## Origins and Licensing

See [Third-party notices](https://github.com/shuqi2077/RUDA/blob/main/THIRD_PARTY_NOTICES.md) for upstream attributions (including CubeCL, Burn, FlashInfer, and Reference-LAPACK).

Original Ruda software code is licensed under the **[Apache 2.0 + NO CLAUDE License](https://github.com/shuqi2077/RUDA/blob/main/LICENSE)** (`LicenseRef-ApacheNC-2.0` — standard Apache-2.0 commercial and open-source permissions for all users except the excluded Anthropic/Claude entities specified in Section 10). Migrated third-party components retain their original `MIT OR Apache-2.0` licenses.
