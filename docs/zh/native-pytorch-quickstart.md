# 原生 PyTorch 快速上手

[文档首页](README.md) · [原生 API](native-pytorch-api.md) · [包完整说明](../../ruda-torch/README.md) · [English](../en/native-pytorch-quickstart.md)

`ruda-torch` 通过 PyTorch `PrivateUse1` 机制将 RUDA 注册为原生跨芯片运行时（支持单卡 `ruda:0` 与多卡并行 `ruda:0..N`），统一覆盖 **NVIDIA Direct-PTX（零 `nvcc`）、华为昇腾 CANN、AMD ROCm、Apple Metal、WebGPU/Vulkan/DX12、主机 CPU 及自定义 C-ABI 硬件插件**，并提供**双向零拷贝 DLPack 显存互通**与**一行代码零改动接管 `.cuda()` Hugging Face 模型**。

## 1. 安装 `ruda-torch`

### 方式 A：使用 v0.4.0 预编译 Wheel 或 Google Colab（免编译 Rust / C++）

可直接在浏览器打开 [Google Colab 快速体验 Notebook](https://colab.research.google.com/github/shuqi2077/RUDA/blob/main/examples/notebooks/ruda_colab_quickstart.ipynb)，或直接安装内置 Release 优化版 Rust 原生库与 C++ 扩展（**ABI 10**）的 [v0.4.0 Release wheel](../../ruda-torch/README.md#release-wheels)：

```sh
# Linux x86_64（Ubuntu 24.04 预编译包：CPython 3.13 + PyTorch 2.10.0+cu126）
export RUDA_CUDA_COMPILER=ptx RUDA_PTX_VERSION=8.0
python -m pip install 'torch==2.10.0+cu126' --index-url https://download.pytorch.org/whl/cu126
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-linux_x86_64.whl --no-deps
```

```powershell
# Windows x86_64（预编译包：CPython 3.13 + PyTorch 2.13.0+cu130）
$env:RUDA_CUDA_COMPILER = 'ptx'; $env:RUDA_PTX_VERSION = '8.0'
python -m pip install 'torch==2.13.0+cu130' --index-url https://download.pytorch.org/whl/cu130
python -m pip install https://github.com/shuqi2077/RUDA/releases/download/v0.4.0/ruda_torch-0.4.0-cp313-cp313-win_amd64.whl --no-deps
```

### 方式 B：针对 Python 3.10–3.13 及任意 PyTorch 版本从源码构建

`ruda-torch` 完整支持 CPython `3.10`、`3.11`、`3.12` 与 `3.13`。准备好 Rust/Cargo、已安装 PyTorch 与 setuptools 的 Python 以及 C++20 编译器（Windows 下使用 x64 MSVC 开发者终端）：

```sh
git clone https://github.com/shuqi2077/RUDA.git
cd RUDA
cargo build --release --locked -p ruda-torch-native
export RUDA_TORCH_LIBRARY="$PWD/target/release/libruda_torch_native.so"  # Windows: target\release\ruda_torch_native.dll
python -m pip install --no-build-isolation --no-deps -e ./ruda-torch/python
```

导入 `ruda_torch` 前可选择目标硬件后端与 Direct-PTX 版本：

```sh
export RUDA_TORCH_BACKEND=auto      # auto | cuda | rocm | metal | wgpu | cpu | ascend | <自定义插件>
export RUDA_CUDA_COMPILER=ptx       # 零 nvcc 纯 Rust 直出 PTX（安装了 CUDA Toolkit 时也可设为 nvrtc）
export RUDA_PTX_VERSION=8.0         # 选择当前显卡驱动支持的 PTX 版本
```

SHA-256 校验、Colab 预编译包以及自定义硬件插件开发（`ruda_torch_plugin.h`）详见 [安装指南](../../ruda-torch/README.md#build-and-install) 与 [Linux/Colab 预编译包说明](../../ruda-torch/README.md#linuxcolab-precompiled-bundle)。

---

## 2. 在 `ruda:0` 上运行并与外部框架零拷贝共享 DLPack 显存

可在 `ruda:0` 上直接创建或传输张量，并通过 DLPack（`v0.8` 与 `v1.0+`）与 `torch.cuda`、CuPy、JAX 或 Triton **零字节拷贝**共享同一块设备显存指针：

```python
import torch
import ruda_torch

x = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
w = torch.randn(1024, 1024, device="ruda:0", dtype=torch.float16)
y = torch.mm(x, w)
ruda_torch.synchronize()

# 双向零拷贝 DLPack 导出与导入（设备指针完全一致，0 字节复制）
ext = torch.from_dlpack(y)
assert ext.data_ptr() == y.data_ptr()

back = ruda_torch.from_dlpack(ext)
assert back.data_ptr() == ext.data_ptr()
print("当前后端:", ruda_torch.active_backend(), "执行计数:", ruda_torch.execution_stats())
```

---

## 3. 一行代码接管未修改的 `.cuda()` 模型并自动融合 MoE / GQA

对于硬编码了 `.cuda()`、`device="cuda"` 或 `torch.autocast("cuda")` 的第三方脚本及 `trust_remote_code` Hugging Face 模型，无需修改模型源码即可直接切至 RUDA 执行：

```python
import torch
import ruda_torch

# 全局重定向 .cuda()、device="cuda" 与 torch.cuda.* 调用（也可用 `with ruda_torch.cuda_compat():` 局部包裹）
ruda_torch.transfer_to_ruda()

# 可选：将 MoE 模型的 ModuleList 专家权重零额外显存打包为无同步 grouped_gemm，
# 并自动融合 RMSNorm / SwiGLU / RoPE 与分块 KV-Cache 解码：
# ruda_torch.optimize_transformers_inference(model)

a = torch.randn(512, 512, dtype=torch.float16).cuda()  # 实际分配在 ruda:0
b = torch.randn(512, 512, dtype=torch.float16).cuda()
out = (a @ b).cpu()
ruda_torch.restore_cuda()
```

若模型包含 `@triton.jit` 分支，可传入 `ruda_torch.transfer_to_ruda(enable_triton=True)` 通过 `ruda_triton` 下沉执行。

---

## 4. 执行自动微分训练步与原生 `AdamW`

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

关于 FP16/BF16 混合精度存储、FP32 主参数、梯度裁剪及优化器断点恢复契约，请查阅 [原生 PyTorch API 参考](native-pytorch-api.md)。

---

## 5. 图编译、量化微调与多卡并行扩展

- [通用 PyTorch 模型编译（`ruda_torch.compile`）](model-compiler.md)：AOT 前向／反向分段编译、覆盖策略与缓存管理。
- [静态子图（`StaticGraph`）](static-pytorch-graphs.md)：4096 节点固定地址图回放、工作区复用与 Two-Shot TP AllReduce。
- [LoRA 与 NF4 微调](finetuning.md)：流式权重加载、INT2–INT8 / FP4 / FP8 / GPTQ / GGUF 压缩量化与断点续训。
- [多卡并行训练与数据管线](parallel-and-data.md)：`ruda:0..N` 张量并行／FSDP／ZeRO、CUDA IPC/NVLink P2P 与 `ibverbs` RDMA。

---

## 6. 常见问题排查

| 现象 | 排查方式 |
| --- | --- |
| 原生动态库无法加载 | 检查 `RUDA_TORCH_LIBRARY` 是否指向匹配的 `release` 动态库（预编译 wheel 已内置无需设置）；Windows 可通过 `RUDA_TORCH_DLL_DIR` 添加依赖目录。 |
| ABI 版本不匹配 | 从同一源码提交同时重新构建 `ruda-torch-native` 与 Python C++ 扩展（**ABI 10**）。 |
| `PrivateUse1` 已被占用 | 请在尚未加载其他 `PrivateUse1` 后端扩展的独立 Python 进程中导入 `ruda_torch`。 |
| 算子或 dtype 报错不支持 | 查阅 [原生 PyTorch API](native-pytorch-api.md)；eager 模式会显式报错，不会悄悄把张量拷回 CPU 慢速兜底。 |
| 显卡驱动报 PTX 版本不支持 | 调低 `RUDA_PTX_VERSION`（参考 [PTX 后端参考](ptx.md)）或升级 NVIDIA 显卡驱动。 |
