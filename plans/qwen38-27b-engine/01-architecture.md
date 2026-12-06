# 01 - 架构：Zig/ASM 边界与组件

## 1.1 总原则

```
+--------------------------------------------------------------+
|  HTTP server (OpenAI 兼容)                                    |  Zig
|  scheduler: continuous batching + chunked prefill + overlap   |  Zig
|  radix 前缀缓存 | paged KV 表 | 分层 KV (GPU<->CPU offload)    |  Zig
|  SSM 状态池 | 采样器 | GGUF/mmap | BPE | driver API 绑定       |  Zig
+--------------------------------------------------------------+
                     |  显式状态 + 描述符（无对象逃逸）
+--------------------------------------------------------------+
|  GPU 计算核：K1-K11，手写 PTX/SASS                            |  PTX -> cubin
|  (GEMM/GEMV/attention/GDN/epilogue/graph)                    |  @embedFile
+--------------------------------------------------------------+
                     |  cuLaunchKernel
              sm_70 / sm_75 双架构矩阵
```

## 1.2 Zig（非核心，宿主侧）

组件清单（每个 = 一个子目录/子模块，文件 <=400 行，纯函数式）：

| 模块 | 职责 | 状态载体（显式参数，无 class） |
|---|---|---|
| `gguf` | header 解析 / mmap / tensor 索引 | `GgufView`（只读切片 + 元数据表）|
| `tokenizer` | Qwen BPE（gpt2-style）分词/反分词 | `Vocab` + 不可变 merges 表 |
| `cuda` | driver API 绑定：dlopen libcuda，cuInit/cuCtx/cuModule/cuMem/cuStream/cuGraph | `CuDev`（句柄整数包）|
| `kv` | paged KV block 表 + **分层 offload（GPU/CPU 双池）** | `KvState`（块表 + 层位图 + 水位），见 04.2 |
| `ssm` | GDN 状态池：48x[48,128,128] fp32/seq + conv 缓冲 | `SsmPool`（slot 数组 + 空闲链）|
| `radix` | 前缀缓存树（token 序列 -> 块链），SSM 状态在块边界快照 | `RadixTree`（纯函数 insert/lookup/evict）|
| `sched` | continuous batching + chunked prefill + overlap（提交/取回双队列）| `SchedState`（每步 in/out）|
| `sampler` | greedy/top-k/top-p/temp，seed 显式传递 | `SamplerCfg` |
| `http` | 最小 HTTP/1.1 + SSE，OpenAI 兼容路由 | `Server`（io 状态机）|
| `bench` | 带宽/FLOP 屋顶实测 + 端到端基准 | 无状态 CLI |

纯函数式规则（仓库级硬约束）：
- **禁止 class**：用 struct + 自由函数；状态经参数传入、返回值传出（`fn step(s: SchedState, x: In) SchedState`）。
- 不可变优先；需要变化时显式 `var` + 边界隔离（parser/IO 层）。
- 无全局可变单例；设备句柄作为参数贯穿调用链。

## 1.3 手写 PTX/SASS（核心计算核）

内核清单 K1-K11（详细规格在 03 号文档）：

- K1 IQ4_NL GEMM（prefill，mma 主循环）
- K2 IQ4_NL GEMV（decode，dp4a/f16 双路径）
- K3 GQA flash-decode（head_dim 256 拆两半 + paged KV gather）
- K4 causal prefill attention
- K5 GDN chunked scan（prefill）
- K6 GDN recurrent step（decode，warp-per-head）
- K7 融合 epilogue（RMSNorm/RoPE/SiLU/gated-norm/采样）
- K8 conv1d（GDN 前置短卷积）
- K9 lm_head GEMV
- K10 图捕获（cuStreamBeginCapture -> cuGraph 桶）
- K11 MoE grouped GEMM + router（Qwen4 槽位，默认关闭）

宿主不做 x86 SASS 裸机（llm.asm 的启发是"运行时极简 + 手写内核直达硬件"，不是复制其平台）。

## 1.4 双架构矩阵

| | sm_70 (V100) | sm_75 (2080 Ti) |
|---|---|---|
| MMA | m8n8k4（仅 f16 累加）| m16n8k16（fp32 累加）|
| fragment 装载 | 手工 ld.global/st.shared 编排 | ldmatrix |
| 异步拷贝 | 无（软件双缓冲）| 无 cp.async -> 同样软件双缓冲 |
| int8 TC | 无（dp4a 兜底）| 有 |
| PTX 目标 | compute_70 | compute_75 |
| 冒烟策略 | 本机可 JIT compute_70 PTX（R2 待验）| 本机原生 cubin |

目录：`kernels/ptx/sm70/`、`kernels/ptx/sm75/`；同名内核签名一致，host 端按 cuDevice 计算
能力选择模块。形状族模板参数 = (head_dim, n_heads, n_kv, dtype)，禁止层号硬编码。

## 1.5 Qwen4-27B 预留

1. 一切层型/维度由 GGUF config 驱动：`n_blocks/n_gdn/n_full_attn/head_dim/n_heads/n_kv/...` 全部解析所得。
2. 内核按形状族模板化；新形状 -> 同内核新实例，不改代码路径。
3. K11 MoE 槽位：config 出现 `n_experts>1` 时启用 grouped GEMM + router 内核，默认关闭。
4. MTP 层数可变：`nextn_predict_layers` 驱动 draft 深度，不为 1 写死。

## 1.6 运行时能力合成

- vllm 式：paged KV（block 16）+ continuous batching + chunked prefill
- sglang 式：radix 前缀缓存（SSM 状态在块边界快照）+ overlap 调度
- llama.cpp 式：MTP 投机（模型自带 nextn 权重）
- llm.asm 式：极简启动 + n-gram PLE 备选投机
- 本项目新增：**分层 KV offload**（GPU 热层 + CPU pinned 冷层，vLLM offloading 思路的简化版，详见 04.2）
