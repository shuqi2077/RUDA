# 安装与快速开始

[文档首页](README.md) · [下一步：编程指南](programming-guide.md) · [English](../en/getting-started.md) | [日本語](../ja/getting-started.md) | [Deutsch](../de/getting-started.md) | [Русский](../ru/getting-started.md)

在一分钟内跑通 RUDA：既可以直接使用预编译的 `ruda-torch` Python/PyTorch 轮子（无需安装 Rust、C++ 编译器或 `nvcc`），也可以在纯 Rust 项目中直接编译至 NVIDIA Direct-PTX、华为昇腾 CANN、AMD ROCm/HIP、Apple Metal、WebGPU 与主机 CPU。

## 1. 选择你的切入路径

| 使用场景 | 推荐入口 | 是否需要安装 CUDA Toolkit / `nvcc`？ |
| --- | --- | --- |
| 运行 PyTorch 及现有 `.cuda()` 模型（`ruda:0..N`） | [原生 PyTorch 快速上手](native-pytorch-quickstart.md) 或 [Colab 在线运行](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb) | **不需要**（Direct-PTX 仅需显卡驱动） |
| 用纯 Rust 编写跨芯片 GPU Kernel（`#[ruda(launch)]`） | `cargo add ruda --features cuda,direct-ptx` → [编程指南](programming-guide.md) | **不需要**（设置 `RUDA_CUDA_COMPILER=ptx` 时） |
| 在华为昇腾 NPU（`910B` / `310P` / `950DT`）上部署 | [昇腾编译器与 CANN 执行](ascend-guide.md) 与 [`rust-ascend`](https://github.com/shuqi2077/rust-ascend) | **不需要**（在昇腾主机使用 CANN 运行时） |
| 调用矩阵、MoE、FFT 或可微分科学计算库 | [计算库总览](libraries/README.md) → [张量与框架指南](tensor-framework.md) | Direct-PTX / CPU / WGPU / Metal 下**不需要** |
| 本地量化大模型推理（`Qwen3.5` / `Qwen4` / `Llama`） | [模型加载与推理](model-inference.md) | 启用 `--features nvidia-ptx` 时**不需要** |
| 显式使用 CUDA C++ / NVRTC 或挂载厂商 cuBLAS/cuFFT | 设置 `RUDA_CUDA_COMPILER=nvrtc` | **需要**（依赖 `libnvrtc` / CUDA Toolkit） |

---

## 2. 方式 A：60 秒上手 Python / PyTorch（`ruda-torch`）

[RUDA v0.4.0](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0) 提供打包好 Python 层、C++ 扩展与 Release 优化版 Rust 原生库（**ABI 10**）的预编译 wheel，也可以免安装直接打开 [Google Colab 快速体验 Notebook](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb)。

```sh
# Linux x86_64（Ubuntu 24.04 预编译 wheel，CPython 3.13 + PyTorch 2.10.0+cu126）
export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
python -m pip install 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-linux_x86_64.whl --no-deps
```

```powershell
# Windows x86_64（预编译 wheel，CPython 3.13 + PyTorch 2.13.0+cu130）
$env:RUDA_CUDA_COMPILER = 'ptx'; $env:RUDA_PTX_VERSION = '8.0'
python -m pip install 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-win_amd64.whl --no-deps
```

如需针对 CPython `3.10–3.13` 与本地 PyTorch 构建、切换多硬件后端（`RUDA_TORCH_BACKEND=auto|cuda|rocm|metal|wgpu|cpu|ascend`）、使用双向零拷贝 `DLPack` 或一行 `ruda_torch.transfer_to_ruda()` 接管现有 `.cuda()` 模型，请直接阅读 [原生 PyTorch 快速上手](native-pytorch-quickstart.md)。

---

## 3. 方式 B：在纯 Rust 项目中使用 Direct-PTX（零 `nvcc`）

使用 Direct-PTX 路径编写和启动 GPU Kernel **不需要安装 CUDA Toolkit 或 `nvcc`**，仅需：

- **Rust 与 Cargo**（Rust 2024 工具链）及平台常规链接器（Linux `cc` / Windows MSVC）
- **NVIDIA 显卡与常规驱动**（`nvidia-smi` 正常即可，运行时直接通过驱动 `libcuda.so` / `nvcuda.dll` 加载 PTX）

在项目的 `Cargo.toml` 中添加依赖：

```sh
cargo add ruda --features cuda,direct-ptx
```

运行前通过环境变量启用进程内 Direct-PTX 编译器（按显卡与驱动支持的 [PTX 版本](ptx.md) 设置，CUDA 12+ 驱动通常使用 `8.0` 或更高版本）：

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

## 4. 方式 C：从源码仓库运行内置示例与基准测试

克隆仓库可运行完整的编译器、算子基准、`ruLLM` 大模型推理及科学计算示例：

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
```

### 运行 Direct-PTX 驱动与编译缓存验证示例

```sh
# Bash: export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
# PowerShell: $env:RUDA_CUDA_COMPILER='ptx'; $env:RUDA_PTX_VERSION='8.0'
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

`ptx-runtime` 会在内存中将 Rust Kernel IR 直编为 PTX，对多种向量长度执行 GPU FP32 运算、校验尾部哨兵并打印编译缓存命中统计。

### 可选：使用 CUDA C++ / NVRTC 编译路径

仅当你显式设置 `RUDA_CUDA_COMPILER=nvrtc`（或需要挂载外部 `cuBLAS` / `cuSOLVER` / `cuFFT` 动态库）时，才需安装 CUDA Toolkit 并将 `CUDA_PATH` 指向具体版本根目录（例如 Windows 下指向 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6`，而非包含多个版本的父目录；详见 [CUDA 路径解析](../../ruda-driver/cuda/src/lib.rs)）：

```powershell
$env:RUDA_CUDA_COMPILER = 'nvrtc'
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime
```

---

## 5. 下一步阅读

- **PyTorch 与 Hugging Face 模型加速**：[原生 PyTorch 快速上手](native-pytorch-quickstart.md)（多卡 `ruda:0..N`、`transfer_to_ruda()`、零拷贝 `DLPack`、`StaticGraph` 与 MoE 自动融合）。
- **编写 Rust GPU Kernel**：[Ruda 编程指南](programming-guide.md) 与 [示例与教程](samples.md)。
- **华为昇腾 NPU 部署**：[昇腾编译器与 CANN 执行](ascend-guide.md)。
- **故障排查**：[调试与诊断](debugging.md)（驱动加载、PTX 版本匹配与编译缓存定位）。
