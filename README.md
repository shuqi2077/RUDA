# Ruda — Rust High-Performance Computing

![Rust](https://img.shields.io/badge/Rust-2024_Edition-orange?logo=rust&logoColor=white)
[![License: ApacheNC-2.0](https://img.shields.io/badge/License-ApacheNC--2.0-red.svg)](https://github.com/shuqi2077/RUDA/blob/main/LICENSE)
![Language](https://img.shields.io/github/languages/top/shuqi2077/RUDA)
![Forks](https://img.shields.io/github/forks/shuqi2077/RUDA?style=flat)
![Issues](https://img.shields.io/github/issues/shuqi2077/RUDA)
![Last commit](https://img.shields.io/github/last-commit/shuqi2077/RUDA?display_timestamp=committer)

**[Website](https://shuqi2077.github.io/RUDA/) · [Documentation](https://shuqi2077.github.io/RUDA/en/docs/index/)**

[Full-stack API index](docs/en/api-reference.md) · [Tensor recipes](docs/en/tensor-recipes.md) · [Backend composition](docs/en/backend-composition.md) · [Data and storage](docs/en/data-and-storage.md) · [中文文档](docs/zh/README.md)

**English** | [简体中文](https://github.com/shuqi2077/RUDA/blob/main/docs/zh/project.md) | [日本語](https://github.com/shuqi2077/RUDA/blob/main/docs/ja/project.md) | [Deutsch](https://github.com/shuqi2077/RUDA/blob/main/docs/de/project.md) | [Русский](https://github.com/shuqi2077/RUDA/blob/main/docs/ru/project.md)

Ruda is a Rust high-performance computing library, building a complete software stack from GPU kernels, compilers, and runtimes to mathematical computing, tensors, and models.

Ruda is building Rust compilation and execution paths targeting PTX, HIP, and custom ISAs, while retaining the CUDA C++ compilation path. Controlled low-level `unsafe` encapsulation, combined with Rust's type system, ownership, and borrowing at higher levels, balances low-level performance control with higher-level memory safety.

## Quick Start

Requires Git, Rust/Cargo, a linker toolchain, an NVIDIA GPU and driver, and the CUDA Toolkit. See [environment setup](https://github.com/shuqi2077/RUDA/blob/main/docs/en/getting-started.md) for installation details.

### Use a published crate

```sh
cargo add ruda --features cuda
```

Add the [CUDA backend](https://crates.io/ruda-driver-cuda) to your application's `Cargo.toml`:

```toml
[dependencies]
ruda-driver-cuda = { version = "0.1", features = ["direct-ptx"] }
```

The examples below run from a source checkout.

### Clone

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
```

### Run a GPU kernel

Select the direct PTX compiler in your shell:

```sh
# Bash
export RUDA_CUDA_COMPILER=ptx
export RUDA_PTX_VERSION=8.0
```

```powershell
# PowerShell
$env:RUDA_CUDA_COMPILER = 'ptx'
$env:RUDA_PTX_VERSION = '8.0'
```

Then build and run the example:

```sh
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

The example runs FP32 addition on the GPU and prints `PASS` lines and compilation-cache counters. Select a [PTX version](https://github.com/shuqi2077/RUDA/blob/main/docs/en/ptx.md) supported by your GPU and driver.

### Generate text with ruLLM

Place a local Qwen3.5-0.8B model in `./models/qwen35`, or replace the path below with your model directory. Model files are not included; see [model setup](https://github.com/shuqi2077/RUDA/blob/main/docs/en/model-inference.md#prepare-a-local-model).

```sh
cargo run --release --locked -p ruda-llm --features nvidia-ptx --example qwen35_generate -- ./models/qwen35 "The capital of France is" 8 1
```

The example prints the generated text and token IDs. To use the CUDA C++ / NVRTC path instead, set `RUDA_CUDA_COMPILER` to `nvrtc` before running either example.

### Use the native PyTorch backend

`ruda-torch` registers the PyTorch device `ruda:0` on a single NVIDIA GPU. With PyTorch and setuptools installed and a C++20 compiler available, run from the repository root using the PTX environment settings above. On Windows, use an x64 MSVC developer shell.

```sh
cargo build --locked -p ruda-torch-native
python -m pip install --no-build-isolation --no-deps -e ./ruda-torch/python
```

The default loader finds this debug build automatically. Set `RUDA_TORCH_LIBRARY` to the library path when using a release build or another location. The Rust library and C++ extension must both use **ABI 10**; rebuild them together.

```python
import torch
import ruda_torch

x = torch.arange(4, dtype=torch.float32).to("ruda:0")
print((x + x).cpu())
```

[v0.3.0](https://github.com/shuqi2077/RUDA/releases/tag/v0.3.0) provides Linux and Windows x86_64 wheels containing the Python package, C++ extension and Rust native library. Both require CPython 3.13; Linux uses PyTorch `2.10.0+cu126` (built on Ubuntu 24.04), Windows uses `2.13.0+cu130`. The wheel package version is `ruda-torch==0.3.0`. See [release installation](ruda-torch/README.md#release-wheels) for matching packages and commands. `ruda-torch-native` is a source-build component, not a crates.io package.

Linux/Colab users can use [precompiled bundles](ruda-torch/README.md#linuxcolab-precompiled-bundle) from GitHub Releases without compiling Rust or C++ locally. These are not pip wheels; use the matching source revision and the Python, PyTorch and glibc requirements recorded in the bundle manifest.

## Stack Organization

One repository, multiple crates with clearly defined responsibilities. From domain libraries to higher-level frameworks, the stack is organized in layers and developed together.

| Layer | Components |
| --- | --- |
| Shared contracts | `ruda-core` |
| Compilation and kernels | `ruda-compiler`, `ruda-kernel`, macro components |
| Runtime and driver backends | `ruda`, `ruda-driver-cuda/cpu/wgpu/hip` |
| Domain libraries | [ruBLAS](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rublas.md), [ruDNN](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rudnn.md), [ruPRIM](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/ruprim.md), [ruFFT](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rufft.md), [ruRAND](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rurand.md), [ruSPARSE](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rusparse.md) |
| Experimental numerical science | [ruSOLVER](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/rusolver.md), [ruINTEGRATE](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/ruintegrate.md) |
| Collective communication | ruCCL, `ruda-communication` |
| Tensors and frameworks | `ruda-tensor*`, `ruda-autodiff`, `ruda-fusion` |
| PyTorch integration | `ruda-torch-native` (Rust), `ruda_torch` (Python) |
| Models and data | `ruda-model`, `ruda-nn`, `ruda-optim`, `ruda-store`, `ruda-dataset` |

## Native GPU Inference

- **Operators:** Native PyTorch matrix operations use ruBLAS. Storage-aware FP16/BF16 paths, fused last-axis LayerNorm/RMSNorm, and warp-parallel Softmax/reductions reduce intermediate tensors and separate kernel submissions.
- **Scientific operations:** FP32/FP64 and complex GEMM, fused and grouped GEMM, real triangular solves, `torch.linalg` factorizations/solves, and the 1D/2D/nD `torch.fft` families use native GPU libraries. See the [scientific API contracts](docs/en/native-pytorch-api.md#scientific-operations) for dtype, driver, gradient and plan-lifetime restrictions.
- **Paged GQA and MLA:** Public ruDNN kernels read physical KV pages directly for variable-length prefill/decode. `ruda_torch.PagedAttentionPlan` supports `splits=1..32`, FP32 partial-result merging and workspace reuse; the default is `splits=1`. Shared cache writes retain copy-on-write protection.
- **MoE:** Grouped sigmoid routing and segmented expert matrix multiplication use device-side expert offsets. FP16/BF16 Tensor Core execution is opt-in; the existing expert entry point keeps the scalar GPU strategy by default. Fixed-selection router weights and expert projections also expose first-order training, with FP32 router-weight and expert-weight gradients; see the [ruDNN guide](docs/en/libraries/rudnn.md) and [grouped backward](docs/en/libraries/rublas.md).
- **Streams and events:** `ruda_torch.Stream`, `Event` and `record_stream` integrate with the native runtime. Dispatch is synchronous by default; set `RUDA_TORCH_ASYNC=1` before the first native submission to opt in to asynchronous dispatch. Explicit synchronization and host readback still wait for completion.

Floating-cache paged attention requires contiguous FP32/FP16/BF16 tensors of the same dtype on the same device and execution queue. Forward and first-order backward are available, without arbitrary external masks. PyTorch defaults to atomic history gradients; `backward_strategy="ordered"` selects the atomic-free path. Ordered history-row caching and physical-page compaction are opt-in. MLA/MoE are reusable components; complete model adapters must supply projections, positional encoding, routing parameters and cache ownership.

[Packed quantization](docs/en/native-pytorch-api.md#packed-quantization-and-checkpoint-import) adds INT2/3/4/5/6/8, FP4/FP8 Linear and Embedding, standard GPTQ v1/v2 and common GGUF imports, calibration and affine fake quantization. [Quantized KV attention](docs/en/native-pytorch-api.md#quantized-kv-attention) reads packed MHA/GQA/MLA caches directly and is inference-only. The release also includes an [A100-SXM4-40GB tuning archive](docs/en/stack-autotuning.md#distributed-a100-tables); reuse requires matching cache identity and validity, not merely the same GPU model.

## Rust Training and Distributed Tensors

- **Mixed precision:** `Module::to_dtype` preserves parameter IDs, tied aliases and frozen settings. `Fp32MasterOptimizer` wraps an existing optimizer with FP32 master parameters; explicit FP32 gradient accumulation and loss unscale leave parameter storage in FP16/BF16.
- **Training continuation:** `TrainingRecord::capture_with_dtypes` and `restore_with_dtypes` preserve mixed parameter storage together with optimizer state, scheduler state, pending gradients and caller continuation state.
- **Distributed execution:** `DataParallel` supports token/sample-weighted replicated training and explicit integer/Bool buffer initialization. `ruda_autodiff::collective` supplies differentiable gather, scatter, sum/mean all-reduce and root broadcast; gather/scatter also accept arbitrary axes. The default ruCCL tensor transport is host-staged; [rust-ascend](https://github.com/shuqi2077/rust-ascend) connects the shared contracts to native NPU HCCL.

See [Training and saving state](docs/en/training.md) and the [ruCCL guide](docs/en/libraries/ruccl.md) for API contracts and usage.

## Experimental Numerical Science

`rusolver` adds host real/complex factorizations, SVD, sparse LU, row-partitioned CG and analytic pullbacks. Device paths include small FP32 batched solvers and real FP32/FP64 blocked LU/Cholesky, reusable factors, Householder QR, least squares, eigen and SVD operations. `ruintegrate` adds host quadrature, infinite-domain transforms, RK45, stiff BDF1 and event location. First-order host solver graph integration is opt-in via `ruda-autodiff/solver-host`. [Extended scope](https://github.com/shuqi2077/RUDA/blob/main/docs/en/libraries/science-extended.md).

See the guides for convergence and backend restrictions. The packages are workspace members but not default members.

## Paths to Hardware

- **NVIDIA GPUs:** CUDA C++ → NVRTC → PTX is the default compilation path. Direct IR → PTX generation is also available as an explicit choice. Both execute through the NVIDIA driver.
- **Additional execution backends:** Backend source is available for CPU, WGPU, and HIP. See [Compatibility](https://github.com/shuqi2077/RUDA/blob/main/docs/en/compatibility.md) for the scope of support.

## Explore and Contribute

- [Ruda documentation](https://github.com/shuqi2077/RUDA/blob/main/docs/en/README.md): Quickstart, programming guides, compilers, API references, and compute library manuals.
- [LoRA and NF4 fine-tuning](docs/en/finetuning.md): Prepare local models, supervise causal training, export adapters and resume checkpoints. [中文](docs/zh/finetuning.md).
- [NVIDIA demo](https://github.com/shuqi2077/RUDA/blob/main/docs/en/getting-started.md): Explore the example and its requirements.
- [Contributing guide](https://github.com/shuqi2077/RUDA/blob/main/docs/en/CONTRIBUTING.md): Contribute to operators, compilers, runtimes, and frameworks.

If you care about Rust, GPU kernels, compilers, or high-performance computing, join us in taking this stack further and making it faster.

## Origins and Licensing

[Third-party notices](https://github.com/shuqi2077/RUDA/blob/main/THIRD_PARTY_NOTICES.md)

Original Ruda software code that the project has the right to license is available under the [Apache 2.0 + NO CLAUDE License (ApacheNC-2.0)](https://github.com/shuqi2077/RUDA/blob/main/LICENSE). Third-party files remain under their original licenses; the root license does not override the `MIT OR Apache-2.0` declarations in migrated components.
