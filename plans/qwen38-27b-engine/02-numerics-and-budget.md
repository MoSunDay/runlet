# 02 - 数值推导与预算（显存 / 内存 / 带宽 / FLOP）

## 2.1 模型常量（GGUF 实测）

```
blocks=65(64+1 MTP)  hidden=5120  FFN=17408  Q=24  KV=4  head_dim=256
GDN: conv_k=4 state=128 groups=16 dt_rank=48 inner=6144
full_attention_interval=4 -> 全注意力 16 层, GDN 48 层
量化 IQ4_NL: 每块 32 值, 6bit scale + 4bit lookup
```

## 2.2 KV cache 显存账（全注意力 16 层）

- 每 token 每层：2(K,V) x 4 heads x head_dim 256 x 2B(fp16) = 4096B = 4KB
- 16 层合计：**64KB/token**
- ctx=16K：1 GiB；ctx=64K：4 GiB；ctx=256K：16 GiB（本机不做全驻留）

GDN 层无需 KV cache，只有每序列状态（见 2.3）-> 本模型 KV 压力天然比 dense 模型小 4 倍
（48/64 层无 KV），这是 qwen35 在单卡上的结构性优势。

## 2.3 SSM（GDN）状态账

- 每序列：48 层 x [48, 128, 128] x fp32(4B) ≈ **150 MiB/seq**
- conv 缓冲：48 x 6144 x 4 x fp16 ≈ 2 MiB/seq
- 结论：**batch 预算硬约束是 GDN 状态，不是 KV**：
  - fp32 状态：22GB 卡，模型占 16.53GiB + KV + 激活后，稳态并发 ~12-16 seq
  - fp16 状态（R4 选项）：~75MB/seq -> 并发翻倍，精度风险由 T7 单测把关

## 2.4 总显存预算（2080 Ti 22.5GiB，默认 ctx 16K）

| 项 | 预算 |
|---|---|
| 权重 IQ4_NL | 16.53 GiB |
| 激活/workspace（chunked prefill 512）| 1.2 GiB |
| GPU KV 热层 | 2.0 GiB（32768 token 槽位 @64KB）|
| GDN 状态池 fp32 | 2.0 GiB（约 13 seq）|
| 采样/logits/杂项 | 0.5 GiB |
| 余量（防碎片，预留分配）| ~0.3 GiB |
| **合计** | ~22.5 GiB |

并发超出 GPU KV 热层时 -> **CPU offload 冷层**（2.5）：

## 2.5 KV CPU offload 预算（并发场景核心机制）

- 宿主机内存 62 GiB，可用约 24 GiB -> **CPU 池预算 16 GiB = 262144 token 槽位**
  （64KB/token，pinned memory，cudaHostAlloc 后由 cuMemHostRegister 路径映射）
- 层级语义（详见 04.2）：
  - **GPU 热层**：活跃 seq 当前窗口 + radix 热分支
  - **CPU 冷层**：radix 温分支、被抢占 seq 的完整 KV
  - 淘汰：水位驱动（GPU 池 >85% 触发降层，CPU 池 >90% 触发 LRU 驱逐/整树裁剪）
- 传输账：64KB/token；PCIe3 x16 实效按 ~10-12GB/s 乐观、按实测为准（T14 基准工具前置）
  - 1K token KV = 64MiB -> 单次回迁 ~6ms，**可被一个 decode step（28ms）完全隐藏**
  - 4K token 前缀回迁 = 256MiB -> ~25ms，用 prefetch-on-queue 在 TTFT 关键路径提前
- 隐藏手段：独立 copy stream + 双缓冲 block 组 + decode 描述符提前一步下发（overlap scheduler 协同）
- 红线：offload 开启后 decode p99 增幅 <=10%，否则视为实现缺陷（T17 验收项）

## 2.6 decode 带宽屋顶

- 权重读全部：16.53GiB / step
- 2080 Ti（616GB/s）：28.4ms/step -> **~35 tok/s 单序列屋顶**（GDN 布局 +epilogue 损耗后目标 30-32）
- V100（900GB/s）：20.6ms/step -> **~48 tok/s**（目标 41-43）
- 目标：屋顶 85-90%；MTP 后有效 1.7-2.3x
- 逐层读量对拍（IQ4_NL，每 block）：
  attn-block: QKV 5120x(6144+1024+1024)/2B? -> IQ4 0.5B/权 -> 约 15.6MiB + o_proj 5.2MiB
  gdn-block: in_proj/conv/dt/state 相关约 20MiB + out 5.2MiB（精确值 T14 实测校准）

## 2.7 prefill FLOP 屋顶

- 2 x 27B x N FLOP（近似，MTP 层忽略）
- 2080 Ti fp16 实效 ~80 TFLOPS：4K ctx -> 约 2.8s -> **~1420 tok/s**；目标 >=1000 tok/s
- V100 ~65 TFLOPS：4K -> 约 3.4s -> ~1180 tok/s；目标 >=800 tok/s
- 注意 GDN chunked scan 的 FLOP 另计（约为 FFN 的 30%，T7 专项校准）

## 2.8 数值约定（对齐 R1/R6）

- 全程 fp32 累加；唯一例外 sm_70 m8n8k4 主循环（硬件仅 f16 累加）-> split-K fp32 晋升补偿
- RoPE partial 64 dims @theta=1e7：epilogue 内联，不允许降精度实现
- GDN 状态更新 fp32（offload 不影响 SSM 状态，SSM 永驻 GPU，只按 seq 驱逐）
