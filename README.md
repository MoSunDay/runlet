# runlet

单机单卡极致 LLM 推理引擎：**Zig 宿主 + 手写 PTX/SASS GPU 内核**。

## 定位

- 集四家之长：vllm（PagedAttention / continuous batching）、sglang（RadixAttention / overlap 调度 / FLA GDN）、llama.cpp（GGUF 量化 / MTP / 数值对拍基线）、llm.asm（手写 SASS + 极简运行时方法论）。
- 非核心（宿主侧）用 **Zig**：GGUF 解析 / mmap、BPE tokenizer、CUDA driver API 绑定（dlopen libcuda，零 runtime 依赖）、调度器、分层 KV、SSM 状态池、采样器、HTTP server。
- 核心（GPU 计算核）用**手写 PTX/SASS**：GEMM/GEMV、GQA attention、GDN scan、融合 epilogue、图捕获。
- 纯函数式：全仓库**禁止 class**，状态经函数参数显式传递，不可变数据结构优先。

## 硬件与模型

| 项 | 值 |
|---|---|
| 主力卡 | RTX 2080 Ti 22GB（sm_75：fp16 TC / ldmatrix / int8 TC / dp4a；无 bf16 / cp.async）|
| 第二卡 | Tesla V100（sm_70：m8n8k4 仅 f16 累加；无 ldmatrix / int8 TC）|
| 模型 | Qwen3.8-27B（arch=qwen35，IQ4_NL，16.53 GiB，866 tensors）|
| 结构 | 65 blocks（64+1 MTP），hidden 5120，24Q/4KV，head_dim 256，48 层 GDN + 16 层全注意力，ctx 256K |

## 关键特性

- IQ4_NL 手写 GEMM（prefill）/ GEMV（decode），双路径 dp4a + fp16 TC
- GQA flash-decode：head_dim 256 拆半 + paged KV gather
- GDN（gated delta net）chunked scan（prefill）/ recurrent step（decode）
- 分层 KV cache：GPU 显存热层 + **CPU 系统内存冷层 offload**（并发/长上下文场景，异步预取隐藏 PCIe 延迟）
- OpenAI 兼容 HTTP server（/v1/chat/completions 流式）
- MTP 投机解码（模型自带 nextn 层）+ n-gram PLE 备选
- sm_70 / sm_75 双架构内核矩阵，维度全部由 GGUF config 驱动（Qwen4-27B 预留）

## 目录结构

```
runlet/
  plans/          设计与路线图（当前交付物）
    qwen38-27b-engine/
      00-overview.md            总览与事实清单
      01-architecture.md        Zig/ASM 边界与组件
      02-numerics-and-budget.md 显存/带宽/FLOP 预算推导
      03-kernels.md             K1-K11 内核规格
      04-runtime.md             paged KV / 分层 offload / 调度 / 投机
      05-build-and-api.md       构建管线 / 验证体系 / HTTP API
      06-todo-risk-matrix.md    T0-T17 任务矩阵 + 风险 R1-R9
  src/            Zig 宿主（T3 起落地）
  kernels/        PTX/SASS（T5 起落地：ptx/sm70/ 与 ptx/sm75/）
  build.zig       ptxas -> cubin -> @embedFile
```

## 状态

当前：**第一轮交付完成（T0-T3）**：zig build 管线 + GPU driver-API 双路径 smoke（cubin 直载 / PTX JIT）+ GGUF v3 解析 mmap + Qwen35 tokenizer（vs llama.cpp 2400/2400 = 100% 一致）。详见 `plans/qwen38-27b-engine/07-round1.md`。

P0 = 正确性 + 核心性能（T0-T8） -> P1 = 服务化与吞吐（T9-T14） -> P2 = 稳定性 + Qwen4 预留（T15-T17）。

## 非目标

多 GPU / 分布式、训练、视觉 mmproj、x86 SASS 宿主侧裸机化。
