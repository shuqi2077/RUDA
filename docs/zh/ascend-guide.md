# 昇腾 NPU 编译器、CANN 运行时与大模型推理

[文档首页](README.md) · [编译器指南](compiler-guide.md) · [rust-ascend 仓库](https://github.com/shuqi2077/rust-ascend) · [English](../en/ascend-guide.md)

RUDA 为华为昇腾 NPU（**`Ascend 910B1..B4` (`dav-c220`)、`Ascend 310P3` (`dav-m200`) 与 `Ascend 950DT` (`dav-c310`)**）提供完整的纯 Rust 编译、分布式训练与量化大模型推理软件栈，涵盖全栈运行时 [`rust-ascend` v0.4.0](https://github.com/shuqi2077/rust-ascend)、`ruda-torch-ascend` PyTorch 后端插件、`torch_npu` / DLPack 零拷贝互操作桥接，以及主仓内置的 `ruda-compiler/ascend` CCE 代码生成器。

---

## 1. 架构分层与执行入口

| 层级 | 组件 / 仓库 | 核心能力 |
| --- | --- | --- |
| **全栈昇腾运行时与大模型推理引擎** | [`rust-ascend` v0.4.0](https://github.com/shuqi2077/rust-ascend) | 通过 `aclrtGetSocName()` 自动探测 `910B1..B4`、`310P3` 与 `950DT`，支持跨进程持久化二进制缓存（`~/.cache/rust-ascend`）、`Autodiff<RudaAscend>`、硬件融合 `"BNSD"` FlashAttention、Paged KV-Cache 以及零 Python 依赖的 `INT4`/`INT8`/`W8A8` Qwen3 & Llama SafeTensors 流式推理 |
| **PyTorch 与 `torch_npu` 零拷贝互操作** | `ruda-torch-ascend`（`ruda-torch/plugins/ascend`）与 `rust_ascend::interop` | 通过 `RUDA_TORCH_BACKEND=ascend` 将 PyTorch `ruda:0` 负载跑在昇腾上，支持 **DLPack v1.0** 零拷贝导入导出，或通过 `AscendRuntime::attach_external` 零拷贝挂载进已有 `torch_npu` 进程替换慢算子 |
| **原生 HCCL 可微分集合通信** | `rust_ascend::distributed`（`HcclCommunicator`） | 无需主机内存周转的原生 NPU `HCCL`（`all_reduce`、`all_gather`、`reduce_scatter`、`broadcast`），无缝衔接 `Autodiff` 与 `Fp32MasterOptimizer` 混合精度训练 |
| **公共 Kernel IR → CCE 编译器** | `ruda-compiler/ascend` 与 `rust-ascend-compiler` | 将同一套 RUDA `KernelDefinition` IR 降级为昇腾 CCE（覆盖 **Vector Map**、**32-Lane 行归约**与 **SIMT**），并内置纯 Rust 编写的 **BF16 Cube 矩阵乘生成器**（`ruda-ascend-kernels`） |

```text
#[ruda] Kernel IR / RUDA Tensor / PyTorch (ruda:0)
        │
        ├──► AscendCompiler（Vector Map · 32-Lane Row · SIMT · BF16 Cube）
        │         └──► CANN Bisheng + ld.lld ──► 跨进程磁盘 ELF 缓存 (~/.cache/rust-ascend)
        │
        └──► RudaAscend / ACLNN / 融合 FlashAttention / PagedKvPool / 原生 HCCL
                  └──► Ascend 910B1..B4 · Ascend 310P3 · Ascend 950DT
```

---

## 2. 开箱即用的大模型推理、FlashAttention 与分布式训练（`rust-ascend` v0.4.0）

在应用 `Cargo.toml` 中引入与 **RUDA v0.4.0** 同步发布的 [`rust-ascend`](https://github.com/shuqi2077/rust-ascend)：

```toml
[dependencies]
rust-ascend = { git = "https://github.com/shuqi2077/rust-ascend.git", tag = "v0.4.0" }
```

### 在 910B / 310P / 950DT 上单二进制运行 Qwen3 / Llama 量化推理（零 Python 环境依赖）

```bash
ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest \
  cargo run --locked --release --example qwen3_ascend_generate -- \
    --model /path/to/Qwen3-8B \
    --quant int4 \
    --tokens 1,151644,872,198,9707,151645,198,151644,77091,198 \
    --max-new-tokens 64
```

支持五种量化与精度模式：`--quant none`（原生 BF16）、`int8`（W8A16）、`int8-g128`、`int4`（单字节双权重 W4A16 打包，权重显存压缩 4×）以及 `w8a8`（动态激活量化 `aclnnQuantMatmulV4`）。`PagedKvPool` 支持物理块分页管理与 $O(1)$ 写时复制（Copy-on-Write）前缀共享（`fork_sequence`）。

### 原生自动微分与 `torch_npu` 零拷贝共生

- **NPU 上的完整 RUDA 自动微分**：直接使用 `Tensor::<Autodiff<RudaAscend>, D>` 运行标准 RUDA 模块（`Embedding`、`Linear`、`LoRA`、`RMSNorm`、`LayerNorm`、`RoPE`）、硬件融合 `"BNSD"` `flash_attention`（自动调用 `aclnnFlashAttentionScore` 及反向 `Grad`，`F32` 与滑动窗口自动切换设备端在线 Softmax 流式分块）以及 `DataParallel<Autodiff<RudaAscend>, HcclCommunicator>`。
- **`torch_npu` / PyTorch 零拷贝挂载**：在已初始化 `torch_npu` 的 Python 进程中使用 `AscendRuntime::attach_external(AttachOptions::current_context(0))`（或启用 `ruda-torch-ascend` 插件设置 `RUDA_TORCH_BACKEND=ascend`），即可直接复用当前 `torch.npu.current_stream()` 与 `tensor.data_ptr()`，无需二次初始化 ACL，也无主机内存拷贝。

---

## 3. 主仓底层 CCE 源码生成与 `CannProgram` 契约加载

在 `RUDA` 主仓内部，`ruda-compiler`（`--features ascend`）提供了无需安装 CANN 即可在任意开发机生成昇腾 CCE 源码与契约的底层入口：

### 在无 NPU 主机上导出 CCE 源码与编译契约

```bash
cargo run --locked -p ruda-compiler --no-default-features --features ascend --example ascend_ir -- --op mul --elements 1024 --out ./ascend-mul-ir
```

输出目录包含 `kernel.asc`（生成的 CCE 源码）、`kernel.contract`（目标芯片、入口符号、绑定字节数与启动维度）及 `kernel.common-ir.txt`。

### 使用 CANN Bisheng 构建可加载 `.ruda` 原生算子包

在安装了 CANN 工具链的 Linux 编译机上执行：

```bash
# 连续 FP32 Map 算子（支持 copy, add, mul, silu, silu_mul 及对应 backward）
python3 tools/ascend/build_common_ir.py --toolkit "$ASCEND_HOME_PATH" --op mul --elements 1024 --out ./ascend-mul-1024

# 32-Lane 行归约与归一化算子（支持 row_sum, row_mean, row_max, softmax, log_softmax, rms_norm 及对应 backward）
python3 tools/ascend/build_common_ir.py --toolkit "$ASCEND_HOME_PATH" --op rms_norm --elements 12288 --row-width 4096 --epsilon 0.00001 --out ./ascend-rms
```

若仅需在本地检视生成的 CCE C++ 源码而跳过 `bisheng` / `ld.lld` 链接，可附加 `--emit-only`。

### 会话生命周期与安全校验

- **独立进程独占模式**：`CannSession::open_exclusive`（或针对 CANN 9 拆分库 `libnnopbase.so`、`libopapi_math.so`、`libopapi_nn.so` 的 `open_exclusive_libraries`）负责初始化并持有 ACL 上下文与流。
- **外部上下文借用模式**：`CannSession::attach` / `attach_libraries` 借用调用方（如 `torch_npu`）已初始化的上下文与流。
- **加载期契约校验**：`CannProgram::load` 在上板执行前严格核对生成源码摘要、目标文件摘要、绑定字节长度与 128 KiB UB 片上内存预算（要求 `ExecutionMode::Checked` 与 64 位地址）。

---

## 4. 源码与 API 索引

- **全栈昇腾运行时、大模型推理与 HCCL**：[`shuqi2077/rust-ascend`](https://github.com/shuqi2077/rust-ascend) 与 [`ruda-torch/plugins/ascend`](../../ruda-torch/plugins/ascend)。
- **主仓编译器降级实现**：[`ruda-compiler/src/ascend/mod.rs`](../../ruda-compiler/src/ascend/mod.rs)、[Map 算子定义](../../ruda-compiler/src/ascend/programs.rs) 与 [32-Lane 行算子定义](../../ruda-compiler/src/ascend/row_programs.rs)。
- **构建脚本与 CLI**：[`tools/ascend/build_common_ir.py`](../../tools/ascend/build_common_ir.py) 与 [`ruda-compiler/examples/ascend_ir.rs`](../../ruda-compiler/examples/ascend_ir.rs)。
- **原生 BF16 Cube 矩阵内核**：[`ruda-ascend-kernels`](../../ruda-ascend-kernels) 与 [`ruBLAS/src/cann.rs`](../../ruBLAS/src/cann.rs)。
