# Ruda — 全栈 Rust GPU 高性能计算与跨芯片原生 PyTorch 后端

![Rust](https://img.shields.io/badge/Rust-2024_Edition-orange?logo=rust&logoColor=white)
[![Release](https://img.shields.io/github/v/release/shuqi2077/RUDA?color=brightgreen)](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb)
[![License: Apache-2.0 (No-Claude)](https://img.shields.io/badge/License-Apache--2.0_(No--Claude)-blue.svg)](../../LICENSE)

[English](../../README.md) | **简体中文** | [日本語](../ja/project.md) | [Deutsch](../de/project.md) | [Русский](../ru/project.md)

**[官方网站](https://shuqi2077.github.io/RUDA/zh/) · [中文文档总览](README.md) · [v0.4.0 预编译 Wheel 下载](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0) · [昇腾配套栈 rust-ascend](https://github.com/shuqi2077/rust-ascend)**

**Ruda** 是全栈纯 Rust GPU 高性能计算生态与跨芯片原生 PyTorch 后端：用类型安全的纯 Rust 编写设备内核，**无需安装 `nvcc` 或 `NVRTC`** 直接编译至 **NVIDIA PTX 8.0+**（涵盖 Hopper `wgmma` 与 Blackwell `tcgen05`），并统一支持 **华为昇腾 CANN（`910B` / `310P` / `950DT`）、AMD HIP/ROCm、Apple Metal、WebGPU/SPIR-V 与主机 CPU**；既可在纯 Rust 中调用九大领域与科学计算库（`ruBLAS`、`ruDNN`、`ruLLM`、`ruCCL`、`ruSOLVER`、`ruINTEGRATE`、`ruFFT`、`ruSPARSE`、`ruTENSOR`），也可在 PyTorch 中通过 `device="ruda:0"` 或一行 `ruda_torch.transfer_to_ruda()` 零改代码加速现有 `.cuda()` 模型。

---

## 为什么选择 RUDA？

| 核心能力 | RUDA v0.4.0 已交付实现 |
| --- | --- |
| **零 `nvcc` / 零 `NVRTC` 直编 PTX** | 纯 Rust 进程内毫秒级直出 PTX 8.0+，原生覆盖 **Hopper SM90 异步 `wgmma` + TMA**、**Blackwell SM100 `tcgen05`** 线程束特化 GEMM 流水线、FP8 / NVFP4 / MXFP4 块缩放矩阵指令及跨进程磁盘缓存，同时保留可选 NVRTC C++ 路径。 |
| **跨芯片原生 PyTorch 后端（`ruda:0..N`）** | 注册独立 `PrivateUse1` 运行时 `ruda_torch`，支持多后端切换（`cuda`/`rocm`/`metal`/`wgpu`/`cpu`/`ascend`/C 插件）、**双向零拷贝 DLPack**、**4096 节点 `StaticGraph`**（含 Two-Shot TP AllReduce）、`ruda_torch.compile`、`ruda-triton` 内核下沉，以及一行 `transfer_to_ruda()` 零改动接管现有 `.cuda()` 脚本。 |
| **华为昇腾 NPU 原生全栈支持** | 同一套 Rust Kernel IR 直编昇腾 `910B1..B4` / `310P3` / `950DT`（CCE/SIMT/BF16 Cube），联动 [`rust-ascend` v0.4.0](https://github.com/shuqi2077/rust-ascend) 提供硬件融合 FlashAttention、Paged KV + INT4/W8A8 Qwen3/Llama 推理、原生 HCCL 可微分集合通信及 `torch_npu` 零拷贝挂载。 |
| **竞赛级 LLM 与 MoE 推理引擎** | 原生 Rust Paged GQA/MLA、Split-KV 解码、滑动窗口 Flash Prefill、**Grouped-FP8 DashMoE 专家融合**、INT2–INT8 GPTQ/GGUF 与量化 KV 注意力，以及 `ruLLM` OpenAI 兼容服务（Qwen2 / Qwen3.5 / Qwen4 GGUF）。 |
| **RDMA 分布式与可微分科学计算** | `ruCCL` 原生支持 CUDA IPC/NVLink P2P 与 `ibverbs` RDMA 跨机通信；`ruSOLVER`（实数/复数 LU、Cholesky、QR、SVD、稀疏 LU、分布式 CG 及解析反向梯度）与 `ruINTEGRATE`（数值积分、RK45、刚性 BDF1）直接桥接 `ruda-autodiff` 与 `torch.linalg` / `torch.fft`。 |

---

## 一眼看懂：零改动接管 PyTorch 或纯 Rust 直出 PTX

**1. 在 PyTorch 中使用 `ruda:0`、零拷贝 DLPack 或一行接管 `.cuda()` 模型：**

```python
import torch
import ruda_torch

# 原生 ruda:0 执行 + 双向零拷贝 DLPack 显存共享
x = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
w = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
y = torch.mm(x, w)
assert torch.from_dlpack(y).data_ptr() == y.data_ptr()

# 一行代码将未修改的 Hugging Face .cuda() 模型重定向至 RUDA（可选自动融合 MoE / GQA）
with ruda_torch.cuda_compat():
    z = torch.randn(4, 4).cuda()  # 实际分配并执行在 ruda:0
```

**2. 用纯 Rust 编写跨芯片 GPU Kernel（`#[ruda(launch)]` → Direct-PTX / HIP / Metal / WGPU / 昇腾 CCE）：**

```rust
use ruda::prelude::*;

#[ruda(launch)]
fn saxpy(a: f32, x: &Array<f32>, y: &Array<f32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < out.len() {
        out[ABSOLUTE_POS] = a * x[ABSOLUTE_POS] + y[ABSOLUTE_POS];
    }
}
```

---

## 快速开始

### 方式 A：60 秒安装预编译 `ruda-torch` Wheel（无需本地编译 Rust / C++，无需 `nvcc`）

可直接点击 **[在 Google Colab 在线运行](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb)**，或直接安装 [RUDA v0.4.0](https://github.com/shuqi2077/RUDA/releases/tag/v0.4.0) 预编译包（内置 **ABI 10** Release 原生库；源码与 CI 构建同时支持 CPython `3.10–3.13`）：

```sh
# Linux x86_64（Ubuntu 24.04，CPython 3.13，PyTorch 2.10.0+cu126）
export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
python -m pip install 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-linux_x86_64.whl --no-deps
```

```powershell
# Windows x86_64（CPython 3.13，PyTorch 2.13.0+cu130）
$env:RUDA_CUDA_COMPILER = 'ptx'; $env:RUDA_PTX_VERSION = '8.0'
python -m pip install 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-win_amd64.whl --no-deps
```

兼容细节与 SHA-256 校验见 [Release 安装说明](../../ruda-torch/README.md#release-wheels)、[Linux/Colab 预编译包](../../ruda-torch/README.md#linuxcolab-precompiled-bundle) 及 [原生 PyTorch 快速上手](native-pytorch-quickstart.md)。

### 方式 B：在 Rust 项目中引入已发布 Crate（零 `nvcc`）

```sh
cargo add ruda --features cuda,direct-ptx
```

直接依赖 [CUDA 驱动后端](https://crates.io/crates/ruda-driver-cuda) 时，在 `Cargo.toml` 中配置 `ruda-driver-cuda = { version = "0.4", features = ["direct-ptx"] }`，并在运行环境设置 `RUDA_CUDA_COMPILER=ptx` 与驱动支持的 `RUDA_PTX_VERSION`（详见 [安装与快速开始](getting-started.md) 及 [PTX 后端参考](ptx.md)）。

### 方式 C：从源码运行内核、大模型推理与基准套件

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0

# 1. 运行 Direct-PTX 内核与持久化编译缓存验证
cargo run --release --locked -p ruda-driver-cuda --features direct-ptx --example ptx-runtime

# 2. 使用 ruLLM 运行本地 Qwen3.5 / Qwen4 GGUF 推理（见 model-inference.md）
cargo run --release --locked -p ruda-llm --features nvidia-ptx --example qwen35_generate -- ./models/qwen35 "The capital of France is" 8 1
```

---

## 软件栈分层架构

全工作区除底层驱动与 DSL 边界外强制启用 `unsafe_code = "forbid"`，并对跨步字节区间、向量对齐与设备缓冲区生命周期做严格边界校验：

| 层级 | 组件 |
| --- | --- |
| 公共契约 | `ruda-core` |
| 编译器与内核前端 | `ruda-compiler`（Direct-PTX、C++/NVRTC、SPIR-V、WGSL、MLIR、昇腾 CCE）、`ruda-kernel`、`ruda-triton` |
| 运行时与硬件驱动 | `ruda`、`ruda-driver-cuda`、`ruda-driver-hip`、`ruda-driver-metal`、`ruda-driver-wgpu`、`ruda-driver-cpu`、`ruda-driver-cann` |
| 领域计算库 | [ruBLAS](libraries/rublas.md)、[ruDNN](libraries/rudnn.md)、[ruPRIM](libraries/ruprim.md)、[ruFFT](libraries/rufft.md)、[ruRAND](libraries/rurand.md)、[ruSPARSE](libraries/rusparse.md)、[ruTENSOR](libraries/rutensor.md) |
| 数值与科学计算 | [ruSOLVER](libraries/rusolver.md)、[ruINTEGRATE](libraries/ruintegrate.md)（详见 [扩展范围](libraries/science-extended.md)） |
| 分布式集合通信 | [ruCCL](libraries/ruccl.md)（IPC/NVLink P2P、`ibverbs` RDMA、昇腾 HCCL 契约）、`ruda-communication` |
| 张量与自动微分 | `ruda-tensor*`、`ruda-autodiff`、`ruda-fusion` |
| 原生 PyTorch 运行时 | `ruda-torch-native`、`ruda-torch-ascend`、`ruda_torch`（Python `cp310–cp313`，多卡 `ruda:0..N`） |
| 模型、训练与服务 | `ruLLM`（[推理指南](model-inference.md)）、`ruda-train`、`ruda-model`、`ruda-nn`、`ruda-optim`、`ruda-onnx`、`ruda-store`、`ruda-dataset` |

---

## 文档导航与参与

- [中文文档总目录](README.md)：按任务索引的快速上手、编译器手册、API 签名与计算库参考。
- [原生 PyTorch API](native-pytorch-api.md) 与 [LoRA / NF4 微调指南](finetuning.md)：混合精度训练、量化导入与断点恢复。
- [昇腾 NPU 编译器与 CANN 执行](ascend-guide.md)：`910B / 310P / 950DT` 编译缓存、量化推理与 `torch_npu` 互操作。
- [全栈自动调优](stack-autotuning.md) 与 [贡献指南](CONTRIBUTING.md)。

## 来源与许可

第三方致谢与上游版权声明（含 CubeCL、Burn、FlashInfer、SageAttention 与 Reference-LAPACK）见 [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)。

项目自身有权授权的 Ruda 原创软件代码采用 [Apache 2.0 + NO CLAUDE License (ApacheNC-2.0)](../../LICENSE)。第三方文件继续适用其原有许可；迁入组件中的 `MIT OR Apache-2.0` 声明不会被根许可证覆盖。
