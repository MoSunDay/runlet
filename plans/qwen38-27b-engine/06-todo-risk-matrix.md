# 06 - 任务矩阵 T0-T17 与风险 R1-R9

## 6.1 任务矩阵

| ID | 任务 | 优先级/阶段 | 完成定义与验收 | 依赖 |
|---|---|---|---|---|

> 进度：**T0 ✅ T1 ✅ T2 ✅ T3 ✅**（第一轮交付，实测见 `07-round1.md`）。下一项：T4 参考前向。
| T0 | 仓库脚手架：.gitignore/README/plans/ + push main | P0/阻塞排除 | push 成功，git status 干净 | - |
| T1 | clone 4 参考仓库到 link_repos，SHA 记录 | P0 | 4 仓库就位，SHA 入 plans/REPOS.sha | T0 |
| T2 | build 管线：ptxas sm_70/sm_75->cubin->embed；driver-API hello kernel | P0 | 2080Ti cubin 直载 + compute_70 PTX JIT 双路径跑通 | T0 |
| T3 | GGUF 解析 + mmap + Qwen BPE（Zig）| P0 | 866 tensors 全解析；tokenizer vs llama.cpp 100% 一致 | T0 |
| T4 | qwen35 前向（Zig 参考内核，fp16/32，单序列）| P0 | 贪心 200x256：top1>=99%，KL64<=1e-3 | T3 |
| T5 | K1/K2 IQ4_NL GEMM/GEMV PTX（sm_75 优先）| P0 | 单核 >= ggml mmq/mmvq x1.1；端到端 decode >= 基线x1.15 | T4 |
| T6 | K3/K4 attention + K7 融合 epilogue | P0 | prefill >=1000 tok/s@4K（2080Ti）| T5 |
| T7 | K5/K6 GDN PTX（先递归后 chunked）+ K8 | P0 | vs Zig 标量参考 1e-4 | T4 |
| T8 | sm_70 全量内核 + 远端节点接入部署 | P0/回归 | 远端节点 parity 同 T4；decode >= 屋顶 85% | **gating: ssh** |
| T9 | paged KV + continuous batching + chunked prefill | P1 | b=32 聚合 >= b=1x8；无 OOM@16K b=16 | T5-T7 |
| T10 | 图捕获（桶 1/8/32/64）+ overlap 调度 | P1 | decode 尾延迟 -20%；CPU <15% | T9 |
| T11 | MTP 投机（1 层 draft）| P1 | 接受率 >=55%，有效 >=1.7x | T9 |
| T12 | radix 前缀缓存（SSM 锚点快照）| P1 | 多轮对话 TTFT -50% | T9 |
| T13 | OpenAI 兼容 server（SSE/health/metrics）| P1 | curl 冒烟 + SDK 跑通；断流安全 | T9 |
| T14 | bench 体系 + BENCH.md + 带宽/PCIe 实测工具 | P1 | 数据入库；含 offload 迁移带宽基准 | T2 |
| T15 | 2h 浸泡（64 并发、prefix on、offload on）| P2 | VRAM/RSS 无斜率；迁移收支平衡 | T13 |
| T16 | Qwen4-27B 适配验证（config 驱动 + MoE 槽位）| P2 | mock config 通过解析与图构建 | T13 |
| **T17** | **KV cache CPU offload（分层 KV）** | **P1（新需求，用户指定）** | GPU/CPU 双池 + 水位降/升层 + copy stream 重叠；**并发超 GPU 池场景无 OOM**、decode p99 增幅 <=10%（02.5/04.2）| T9、T14 |

执行顺序约束：T17 在 T9 之后、T13 之前插入（server 上线即应承载并发场景）；
bench（T14）的 PCIe/迁移基准提前到 T17 开发前拿到实际带宽，避免凭空预算。

## 6.2 风险矩阵

| ID | 风险 | 缓解 | 归属 |
|---|---|---|---|
| R1 | Volta mma 仅 f16 累加（精度）| split-K fp32 晋升；T4 阈值把关 | K1/sm_70 |
| R2 | m8n8k4 在 sm_75 JIT 兼容性未知 | T0 后 spike；失败则 sm_70 验证移至远端节点（已初步缓解：driver 565 JIT sm_70 PTX 通过，07-round1）| T2 |
| R3 | GDN chunked scan 复杂 | 先递归后 chunked；语义对照 gated_delta_net.cu + sglang FLA | T7 |
| R4 | SSM 150MB/seq 的 batch 预算 | LRU 驱逐 + fp16 状态选项（精度 T7 把关）| 02.3 |
| R5 | 22GB 显存紧 | 默认 ctx 16K + 预留分配表（02.4）| T9 |
| R6 | 无 bf16 | 全程 fp32 累加（Volta 例外并监控）| 全局 |
| R7 | zig 0.16 API 漂移 | 锁定 0.16.0；漂移实录见 07-round1 §7.5（已缓解）| T2 |
| R8 | fork 漂移（基线变动）| 钉 SHA、golden 重生成 | T1/T4 |
| **R9** | **offload 传输争抢带宽 / PCIe 实际带宽未知** | **独立 copy stream + 块组批量 + desc 提前下发；T14 先实测 PCIe 双向带宽再定 zcopy 默认；p99 红线 10%** | **T17** |
| R10 | pinned host 池 16GB 占满系统内存（宿主 62G/可用 24G）| 池容量可配 + 水位 90% 驱逐；启动时探测可用内存自适应上限 | T17 |

## 6.3 gating 与外部依赖

1. **V100 远端节点 ssh 接入信息**（影响 T8，不阻塞 T0-T7/T17）。
2. 其余全部自足：模型/工具链/基线/参考仓库均已就绪。

## 6.4 本轮（T0/T1）已完成动作

- [x] .gitignore + README + plans/（7 文档）
- [x] link_repos 4 仓库 clone + SHA 记录
- [x] push origin main
