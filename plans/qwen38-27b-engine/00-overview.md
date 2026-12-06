# 00 - 总览与事实清单（qwen38-27b-engine）

## 0.1 一句话

在 `runlet` 中构建单机单卡极致 LLM 推理引擎：Zig 宿主（非核心）+ 手写 PTX/SASS 计算核（核心），
对 Tesla V100 (sm_70) 与 RTX 2080 Ti 22GB (sm_75)、Qwen3.8-27B（qwen35 混合 GDN+全注意力，IQ4_NL）
做深度适配，并从第一天起为 Qwen4-27B 预留扩展点。

## 0.2 目标

1. OpenAI 兼容 HTTP 服务（单机单卡），decode/prefill 性能压到屋顶线 85-90%。
2. 正确性以 llama.cpp（MoSunDay fork，已支持 qwen35）为唯一对拍基线。
3. 并发场景：paged KV + continuous batching + **KV cache CPU offload**（系统内存冷层）。
4. 一切层型/维度由 GGUF config 驱动，禁止硬编码 65/48/16。

## 0.3 非目标

- 多 GPU / 分布式 / 张量并行
- 训练 / finetune
- 视觉 mmproj（`/root/models/mmproj-BF16.gguf` 存在但不做）
- x86 SASS 宿主侧裸机化（参考 llm.asm 方法论即可）

## 0.4 已确认事实

### 模型（GGUF header 实测）

| 项 | 值 |
|---|---|
| 文件 | `/root/models/Qwen3.8-27B-Cold-Fusion-GAIN-V1.1-NM-DAU-NEO-MAX-NEO-MTP-IQ4_NL.gguf` |
| 大小 | 16.53 GiB，866 tensors，arch=`qwen35`（混合 GDN+全注意力，非 dense llama） |
| 量化 | IQ4_NL（32 值块，6bit scale + 4bit lookup） |
| blocks | 65（64 主 + 1 MTP，`nextn_predict_layers=1`） |
| 主干 | hidden=5120，FFN=17408，24Q/4KV heads，head_dim=256 |
| RoPE | partial 64 dims，theta=1e7 |
| GDN | conv_k=4，state=128，groups=16，dt_rank=48，inner=6144 |
| 混合 | `full_attention_interval=4` -> 16 层全注意力 + 48 层 GDN |
| ctx | 256K（本机默认压 16K，见 02 预算） |
| tokenizer | gpt2-style BPE |

### 本机 GPU

- RTX 2080 Ti **22GB**（sm_75，22528MiB）
- 有：fp16 tensor core、ldmatrix、int8 TC、dp4a
- 无：bf16 TC、cp.async（sm_80 才有）
- PCIe：运行期需实测（空闲态报告 gen1 x8，不可信；带宽基准归入 T14）

### V100（远端节点）

- 用户提供 V100 远端节点，**ssh 接入信息未就绪**（gating T8，不阻塞 T0-T7）
- sm_70：m8n8k4 f16（仅 f16 累加）、无 ldmatrix/cp.async/int8-TC、有 dp4a

### 工具链

| 项 | 值 |
|---|---|
| zig | 0.16.0（targets 含 nvptx64-cuda sm_70/sm_75）**锁定不升级** |
| CUDA | 12.8 toolkit 在 `/usr/local/cuda-12.8`（nvcc/ptxas/cuobjdump/nvdisasm 齐全，未入 PATH）|
| driver | 565.77 |

### 宿主机内存（KV offload 预算依据）

- 物理内存 62 GiB，当前可用 ~24 GiB
- -> CPU KV 冷层池预算 **16 GiB**（约 262K token 槽位，pinned memory），见 02.4

### 基线与参考

- 基线：`/root/llama.cpp`（MoSunDay fork）已支持 qwen35 且有 CUDA 构建（gated_delta_net.cu、
  ssm-scan/conv.cu、fattn-mma/wmma、mmq/mmvq；build/bin 有 llama-cli/server）-> 数值对拍 + 性能基线
- 参考仓库（clone 至 `link_repos/`，gitignored）：
  - vllm（PagedAttention / continuous batching / KV offloading 策略）
  - sglang（RadixAttention / overlap scheduler / FLA GDN kernels）
  - llama.cpp（MoSunDay fork，与本地基线同源）
  - alesha-pro/llm.asm（手写 SM86 SASS + 极简运行时 + n-gram PLE，方法论标杆）
- SHA 快照见附录 0.7

### 仓库

- `/root/runlet`，origin=`git@github.com:MoSunDay/runlet.git`，分支 main
- `link_repos/` 为 gitignored 只读参考惯例（沿袭 llm-research-lab / openrusty）

## 0.5 关键结论（详见 02 号文档）

- 全注意力 KV：16 层 x 4KB/token = **64KB/token**（16K ctx = 1GiB，64K = 4GiB）
- GDN 状态：48 层 fp32 state 约 **150MB/seq**（+conv 约 2MB）-> batch 预算硬约束
- Decode 带宽下限：16.53GiB / 616GB/s ≈ **28ms/token**（2080Ti 屋顶约 36 tok/s）；
  V100@900GB/s ≈ 20.6ms（约 48 tok/s）-> 目标取屋顶 85-90%，MTP x1.7-2.3
- Prefill：2 x 27B x N FLOP；2080Ti fp16 实效约 80 TFLOPS -> 4K 约 2.8s（目标 >=1000 tok/s）

## 0.6 阶段划分

| 阶段 | 任务 | 出口 |
|---|---|---|
| P0 | T0-T8 | 2080Ti + V100 正确性 + 核心单核性能 |
| P1 | T9-T14 | 服务化：paged KV / offload / 批调度 / 投机 / HTTP / bench |
| P2 | T15-T17 | 2h 浸泡稳定 + Qwen4-27B 预留验证 |

## 0.7 附录：参考仓库 SHA 快照

clone 完成后由脚本写入（HEAD SHA，depth=1）：

| 仓库 | HEAD SHA | clone 日期 |
|---|---|---|
| vllm | (见 plans/REPOS.sha) | |
| sglang | (见 plans/REPOS.sha) | |
| llama.cpp | (见 plans/REPOS.sha) | |
| llm.asm | (见 plans/REPOS.sha) | |
