# Native PyTorch quickstart

[Documentation](README.md) · [Native API](native-pytorch-api.md) · [Package guide](../../ruda-torch/README.md) · [中文](../zh/native-pytorch-quickstart.md)

`ruda-torch` registers RUDA as a native multi-backend PyTorch runtime (`ruda:0` and multi-device `ruda:0..N` via `PrivateUse1`), supporting **NVIDIA Direct-PTX (zero `nvcc`), AMD ROCm, Apple Metal, WebGPU/Vulkan/DX12, Host CPU, Huawei Ascend CANN, and custom C-ABI plugins**, together with bidirectional **zero-copy DLPack** interop and **1-line `.cuda()` redirection** for unmodified Hugging Face models.

## 1. Install `ruda-torch`

### Option A: Prebuilt v0.4.0 wheels or Google Colab (No Rust/C++ build)

Try `ruda-torch` immediately in your browser with the [Google Colab quickstart notebook](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb), or install the prebuilt [v0.4.0 release wheels](../../ruda-torch/README.md#release-wheels) (bundling the Python package, C++ extension, and release-optimized Rust runtime at **ABI 10**):

```sh
# Linux x86_64 (Ubuntu 24.04 release wheel: CPython 3.13 + PyTorch 2.10.0+cu126)
export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
python -m pip install 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-linux_x86_64.whl --no-deps
```

```powershell
# Windows x86_64 (release wheel: CPython 3.13 + PyTorch 2.13.0+cu130)
$env:RUDA_CUDA_COMPILER = 'ptx'; $env:RUDA_PTX_VERSION = '8.0'
python -m pip install 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-win_amd64.whl --no-deps
```

### Option B: Build from source for Python 3.10–3.13 & any PyTorch build

`ruda-torch` supports CPython `3.10`, `3.11`, `3.12`, and `3.13`. With Rust/Cargo, Python + PyTorch + setuptools, and a C++20 compiler (use an x64 MSVC developer shell on Windows):

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
cargo build --release --locked -p ruda-torch-native
export RUDA_TORCH_LIBRARY="$PWD/target/release/libruda_torch_native.so"  # Windows: target\release\ruda_torch_native.dll
python -m pip install --no-build-isolation --no-deps -e ./ruda-torch/python
```

Select your execution backend and PTX target before importing `ruda_torch`:

```sh
export RUDA_TORCH_BACKEND=auto      # auto | cuda | rocm | metal | wgpu | cpu | ascend | <plugin>
export RUDA_CUDA_COMPILER=ptx       # zero-nvcc Direct PTX (or 'nvrtc' when CUDA Toolkit is installed)
export RUDA_PTX_VERSION=8.0         # match your NVIDIA driver's supported PTX version
```

See the [package installation guide](../../ruda-torch/README.md#build-and-install) and [Colab precompiled bundles](../../ruda-torch/README.md#linuxcolab-precompiled-bundle) for SHA-256 verification and external plugin registration (`ruda_torch_plugin.h`).

---

## 2. Run tensors on `ruda:0` and share zero-copy DLPack memory

Allocate or move tensors directly onto `ruda:0`, and exchange buffers with `torch.cuda`, CuPy, JAX, or Triton with **zero bytes copied** via DLPack (`v0.8` & `v1.0+`):

```python
import torch
import ruda_torch

x = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
w = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
y = torch.mm(x, w)
ruda_torch.synchronize()

# Zero-copy DLPack export & import (shares identical device pointer!)
ext = torch.from_dlpack(y)
assert ext.data_ptr() == y.data_ptr()

back = ruda_torch.from_dlpack(ext)
assert back.data_ptr() == ext.data_ptr()
print("Active backend:", ruda_torch.active_backend(), "Stats:", ruda_torch.execution_stats())
```

---

## 3. Redirect unmodified `.cuda()` Hugging Face models & fuse MoE/GQA

Third-party scripts and `trust_remote_code` models that hardcode `.cuda()`, `device="cuda"`, or `torch.autocast("cuda")` can run on RUDA without editing model source code:

```python
import torch
import ruda_torch

# Redirect .cuda(), device="cuda", and torch.cuda.* calls to ruda:0..N
ruda_torch.transfer_to_ruda()  # or scope temporarily via `with ruda_torch.cuda_compat():`

# Optional: pack MoE ModuleList experts into zero-sync grouped_gemm banks,
# fuse RMSNorm / SwiGLU / RoPE, and enable chunked KV-cache decoding:
# ruda_torch.optimize_transformers_inference(model)

a = torch.randn(512, 512, dtype=torch.float16).cuda()  # allocated on ruda:0
b = torch.randn(512, 512, dtype=torch.float16).cuda()
out = (a @ b).cpu()
ruda_torch.restore_cuda()
```

Pass `enable_triton=True` to `transfer_to_ruda(enable_triton=True)` when routing `@triton.jit` kernels through `ruda_triton`.

---

## 4. Run a training step with autograd and native `AdamW`

```python
import torch
import ruda_torch

torch.manual_seed(7)
device = torch.device("ruda:0")
model = torch.nn.Sequential(
    torch.nn.Linear(8, 16),
    torch.nn.SiLU(),
    torch.nn.Linear(16, 4),
).to(device)
x = torch.ones(3, 8, dtype=torch.float32).to(device)
target = torch.zeros(3, 4, dtype=torch.float32).to(device)
optimizer = ruda_torch.AdamW(model.parameters(), lr=1e-3)

optimizer.zero_grad(set_to_none=True)
loss = (model(x) - target).square().mean()
loss.backward()
optimizer.step()
ruda_torch.synchronize()
print("loss:", loss.detach().cpu().item())
```

For mixed-precision FP16/BF16 storage, FP32 master weights, gradient clipping, and checkpoint serialization, consult the [Native PyTorch API reference](native-pytorch-api.md).

---

## 5. Compile graphs, quantize models, and scale across GPUs

- [Model compiler (`ruda_torch.compile`)](model-compiler.md): AOT forward/backward compilation, native partition policies, and cache lifecycle.
- [Static subgraphs (`StaticGraph`)](static-pytorch-graphs.md): 4096-node `CudaGraph`-backed fixed-address execution with workspace reuse and Two-Shot TP AllReduce.
- [LoRA and NF4 fine-tuning](finetuning.md): streamed weights, packed INT2–INT8 / FP4 / FP8 / GPTQ / GGUF quantization, and resumable training checkpoints.
- [Parallel training and data](parallel-and-data.md): multi-GPU `ruda:0..N` TP/FSDP/ZeRO, IPC/NVLink P2P, and `ibverbs` RDMA collectives.

---

## 6. Troubleshooting

| Symptom | Resolution |
| --- | --- |
| Native library cannot load | Verify `RUDA_TORCH_LIBRARY` points to the matching `release` library (wheels bundle their own). On Windows, add extra DLL directories via `RUDA_TORCH_DLL_DIR`. |
| ABI mismatch | Rebuild `ruda-torch-native` and the Python C++ extension from the same commit (**ABI 10**). |
| `PrivateUse1` already registered | Import `ruda_torch` in a process where another `PrivateUse1` extension has not already claimed the slot. |
| Unsupported operator or dtype | Check [Native PyTorch API](native-pytorch-api.md); eager `ruda:0` raises explicit errors rather than silently copying tensors to CPU. |
| PTX version error from driver | Lower `RUDA_PTX_VERSION` (see [PTX backend reference](ptx.md)) or update your NVIDIA GPU driver. |
