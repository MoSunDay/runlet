# 04 - 运行时：paged KV / 分层 offload / 调度 / 缓存 / 投机

## 4.1 paged KV（vllm 式）

- block_size=16 token；每块 16 x 64KB = 1MiB（16 层全注意力）
- 块表：`block_table[seq][slot] -> {device: u32 block_idx | host: u32 page_idx | nil}`（tagged union，Zig 显式）
- 分配：GPU 池（2GiB=2048 块）+ CPU 池（16GiB=16384 页）；两级 free list，纯函数分配器：
  `fn alloc(st: KvState, n: usize) struct { st: KvState, ok: bool, idx: BlockRef }`

## 4.2 分层 KV offload（GPU <-> CPU，并发场景核心）

### 状态模型（纯函数式）

```
KvState = {
  gpu_pool: [2048]BlockMeta, host_pool: [16384]PageMeta,
  seq_table: []SeqEntry,        // 每 seq 块链 + 窗口
  radix_ref: RadixNodeIdx,      // 与 radix 树共享块引用计数
  watermark: { gpu_hi: 85%, gpu_lo: 60%, host_hi: 90% },
}
```

### 降层（demote，GPU -> CPU）

- 触发：GPU 池水位 >85%（b 大 / ctx 深时必然发生）
- 候选序：radix 非活跃分支 LRU > 被抢占 seq > 活跃 seq 最旧窗口（最后者仅当仍超水位）
- 粒度：块组（4 块 = 4MiB）批量传输，独立 copy stream，与 decode 计算重叠
- 传输完成前块保持 `migrating` 状态，attention 路径遇之则强制等待（计数事件）
- 实现：双缓冲 staging（cudaHostAlloc pinned，2 x 16MiB），异步 `cuMemcpyAsync(D2H)`

### 升层（promote，CPU -> GPU）

- 触发：radix 前缀命中（T12）或被抢占 seq 恢复；prefetch 在 **调度器提交步** 提前下发（见 4.4 overlap）
- 优先 zero-copy 例外：单块随机读（K3 内稀疏 gather）可直接读 pinned host 页（PCIe 读放大可控时），
  由 desc 标志 `allow_zcopy` 控制，默认关、T17 bench 后定默认
- 红线：offload on 时 decode p99 增幅 <=10%（02.5）

### 正确性

- 块引用计数贯穿 radix/seq/双池；`migrating` 双写窗口禁止（迁移期间块只读）
- 崩溃一致性：迁移用幂等序（先写 host 页 -> 标记 -> 再回收 GPU 块）

## 4.3 radix 前缀缓存（sglang 式）+ SSM 快照

- 树键：token 前缀；值：块链引用（跨池位置透明，见 4.2）
- **SSM 状态在块边界快照**：每 radix 叶保存 48 层 [48,128,128] fp32 状态副本？
  -> 否：150MB/叶不可行。方案：仅对**活跃分支锚点**（最近 2 个分叉点）快照 fp16 状态（~75MB x 2），
  其余命中走"重算 GDN 段"路径（48 层 GDN prefill 便宜：无 KV 反复读）
- 驱逐：与 KV offload 共用水位器；先裁叶，再释放块

## 4.4 continuous batching + chunked prefill + overlap（vllm/sglang 式）

- batch 窗口：decode 桶 b=1/8/32/64（对应 K10 图桶）；GDN 状态池上限 fp32 约 13 seq / fp16 约 26
- chunked prefill：chunk=512 token，插入 decode 间隙（prefill 段与 decode 段不同图，不混捕）
- overlap：调度步 i 提交时，同时准备步 i+1 的 desc（含 prefetch 指令）-> CPU 准备与 GPU 执行重叠
- 抢占：显存紧 -> 先 offload 整 seq KV 至 CPU（不丢上下文，恢复用 promote），再 recompute 兜底

## 4.5 MTP 投机（llama.cpp 式）

- draft = 模型自带 nextn 层（1 层，可配）；verify = 主干批量校验
- decode 主循环：draft k 个 -> 主干一次 verify（b=k+1 并行 token）-> 接受前缀
- n-gram PLE 备选（llm.asm 式）：无 draft 开销的冷启动投机，与 MTP 二选一由 config 决定
- 验收：接受率 >=55%，有效 decode >=1.7x（T11）

## 4.6 采样与输出

- 采样器纯函数：`fn sample(cfg, logits, rng_state) struct { tok, rng_state }`
- 流式输出：token 粒度回调，SSE 帧化在 http 层（05.3）

## 4.7 崩溃与恢复红线

- 2h 浸泡（T15）：VRAM/RSS 无斜率泄漏；offload 迁移计数与释放计数必须收支平衡（内置审计计数器）
