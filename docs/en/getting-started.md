# Installation and Quickstart

[Documentation](README.md) · [Next: Programming guide](programming-guide.md) · [中文](../zh/getting-started.md) | [日本語](../ja/getting-started.md) | [Deutsch](../de/getting-started.md) | [Русский](../ru/getting-started.md)

Get RUDA running in under a minute — either from Python/PyTorch via prebuilt `ruda-torch` wheels (no Rust, C++, or `nvcc` required) or from pure Rust crates targeting NVIDIA Direct-PTX, AMD ROCm/HIP, Apple Metal, WebGPU, Host CPU, and Huawei Ascend CANN.

## 1. Choose your entry point

| Workflow | Recommended path | CUDA Toolkit / `nvcc` required? |
| --- | --- | --- |
| Run PyTorch & unmodified `.cuda()` models (`ruda:0..N`) | [Native PyTorch quickstart](native-pytorch-quickstart.md) or [Open in Colab](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb) | **No** (Direct-PTX needs only an NVIDIA GPU driver) |
| Write portable GPU kernels in pure Rust (`#[ruda(launch)]`) | `cargo add ruda --features cuda,direct-ptx` → [Programming guide](programming-guide.md) | **No** when `RUDA_CUDA_COMPILER=ptx` |
| Deploy on Huawei Ascend NPUs (`910B` / `310P` / `950DT`) | [Ascend compiler & CANN guide](ascend-guide.md) & [`rust-ascend`](https://github.com/shuqi2077/rust-ascend) | **No** (uses CANN runtime on NPU hosts) |
| Use domain & scientific compute libraries (`ruBLAS`, `ruDNN`, `ruSOLVER`) | [Compute libraries](libraries/README.md) → [Tensors and frameworks](tensor-framework.md) | **No** on Direct-PTX / CPU / WGPU / Metal |
| Serve quantized local LLMs (`Qwen3.5` / `Qwen4` / `Llama`) | [Model loading and inference](model-inference.md) | **No** with `--features nvidia-ptx` |
| Optional CUDA C++ / NVRTC JIT or explicit vendor libraries | Set `RUDA_CUDA_COMPILER=nvrtc` | **Yes** (`libnvrtc` / CUDA Toolkit) |

---

## 2. Option A: Python & PyTorch in 60 seconds (`ruda-torch`)

[RUDA v0.4.0](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0) ships precompiled wheels bundling the Python package, C++ extension, and release-optimized Rust runtime (**ABI 10**), or you can launch the zero-install [Google Colab quickstart notebook](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb).

```sh
# Linux x86_64 (Ubuntu 24.04 prebuilt release wheel, CPython 3.13 + PyTorch 2.10.0+cu126)
export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
python -m pip install 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-linux_x86_64.whl --no-deps
```

```powershell
# Windows x86_64 (prebuilt release wheel, CPython 3.13 + PyTorch 2.13.0+cu130)
$env:RUDA_CUDA_COMPILER = 'ptx'; $env:RUDA_PTX_VERSION = '8.0'
python -m pip install 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-win_amd64.whl --no-deps
```

For CPython `3.10–3.13` wheel builds against other PyTorch versions, multi-backend selection (`RUDA_TORCH_BACKEND=auto|cuda|rocm|metal|wgpu|cpu|ascend`), zero-copy `DLPack`, and 1-line `.cuda()` redirection (`ruda_torch.transfer_to_ruda()`), continue to the [Native PyTorch quickstart](native-pytorch-quickstart.md).

---

## 3. Option B: Pure-Rust Direct-PTX crates (No `nvcc` required)

To write and launch GPU kernels in pure Rust without installing `nvcc` or the CUDA Toolkit, you only need:

- **Rust & Cargo** (Rust 2024 edition toolchain) and a standard platform linker (`cc` / MSVC build tools)
- **An NVIDIA GPU and driver** (`nvidia-smi` working; driver provides `libcuda.so` / `nvcuda.dll` JIT loading)

Add `ruda` (or `ruda-driver-cuda` directly) to your `Cargo.toml`:

```sh
cargo add ruda --features cuda,direct-ptx
```

Select the in-process Direct-PTX compiler via environment variables (choose a [PTX version](ptx.md) supported by your NVIDIA driver, such as `8.0` for CUDA 12+ drivers):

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

---

## 4. Option C: Build and run examples from the source workspace

Clone the workspace to run the built-in compiler, runtime, benchmark, and LLM examples:

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
```

### Run the Direct-PTX runtime verification example

```sh
# Bash: export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
# PowerShell: $env:RUDA_CUDA_COMPILER='ptx'; $env:RUDA_PTX_VERSION='8.0'
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

The `ptx-runtime` example compiles FP32 kernels straight to PTX in memory, validates results and tail sentinels across multiple vector lengths, and reports persistent compilation-cache hits.

### Optional: Using the CUDA C++ / NVRTC path

If you explicitly select `RUDA_CUDA_COMPILER=nvrtc` (or link optional vendor libraries such as `cuBLAS` / `cuSOLVER` / `cuFFT`), install a matching CUDA Toolkit and point `CUDA_PATH` to the specific version directory (for example, `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6` on Windows rather than its parent folder; see [CUDA path resolution](../../ruda-driver/cuda/src/lib.rs)):

```powershell
$env:RUDA_CUDA_COMPILER = 'nvrtc'
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

---

## 5. Next steps

- **PyTorch & Hugging Face acceleration:** [Native PyTorch quickstart](native-pytorch-quickstart.md) (`ruda:0..N`, `transfer_to_ruda()`, zero-copy `DLPack`, `StaticGraph`, and MoE fusion).
- **Authoring Rust GPU kernels:** [Programming guide](programming-guide.md) and [Examples and tutorials](samples.md).
- **Huawei Ascend NPUs:** [Ascend compiler and CANN execution](ascend-guide.md).
- **Troubleshooting:** [Debugging and diagnostics](debugging.md) for driver loading, PTX version mismatches, and cache inspection.
