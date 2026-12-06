# 03 - 内核规格 K1-K11 与双架构矩阵

## 3.0 公共约定

- 签名风格：`kernel_<名>_<形状族>(desc, args...)`；desc 含全部形状/步长/表指针，host 端打包。
- 累加：fp32（sm_70 mma 主循环例外，见 02.8）。
- 无 cp.async（sm_70/75 均无）-> 软件双缓冲：`ld.global -> st.shared __syncthreads -> swap`。
- 全部内核允许从 paged 表间接寻址（block 表 gather），K3/K5 显式优化此路径。

## 3.1 K1 - IQ4_NL GEMM（prefill）

- 形状族：[M<=512][K=5120|17408|6144][N 对应]
- sm_75：m16n8k16 + ldmatrix；iq4_nl 反量化 -> fp16 片上 -> mma，fp32 累加
- sm_70：m8n8k4（f16 累加）+ split-K fp32 晋升（K/4 分片，原子或两阶段 reduce）
- 数据流：权重 smem 常驻 tile，激活经寄存器；dequant 与 mma 流水重叠（双缓冲 2 段）
- 验收（T5）：同形状 >= ggml mmq x1.1；端到端 decode >= 基线 x1.15

## 3.2 K2 - IQ4_NL GEMV（decode）

- 形状族：[M=1..8][K 同上][N 同上]
- 双路径：dp4a（int8 dot，iq4 查表转 int8）与 f16 TC 复用 K1 片段（b=8 桶）
- 优化核心：每 warp 独占 N 条带，权重 128B 对齐连续读 -> 打满 L2/DRAM 带宽
- 验收（T5）：>= ggml mmvq 同形状 x1.1

## 3.3 K3 - GQA flash-decode（16 层全注意力，head_dim 256）

- Q 24 头共享 4 KV 头（GQA 6:1）；head_dim 256 -> 拆两半 128x2，online softmax 跨半拼接
- paged KV：block 16 token，块表 gather；**支持 CPU 冷层块指针**（H2D 已就绪的 pinned 页直接映射
  为 zero-copy 读路径，避免多跳；热路径仍是 device 页）
- 布局：1 warp 组/ KV 头 x ctx 分片；smem 仅存 running max/sum
- 验收（T6）：与 K4 数值一致；decode 深度 16K 时 attention 段 <5ms/step

## 3.4 K4 - causal prefill attention

- tile 128x128 causal；fp32 累加；与 K1 共享反量化调度器
- chunked prefill 友好：支持 [chunk] x [prefix+chunk] 的 KV 增量写回 paged 表
- 验收（T6）：4K prompt >=1000 tok/s（2080Ti）

## 3.5 K5 - GDN chunked scan（prefill，48 层）

- 语义对照：sglang FLA + llama.cpp gated_delta_net.cu（两者为准绳，先对拍语义再优化）
- chunk 内并行（chunk=64/128 形状族），chunk 间串行状态传递（fp32）
- head_dim 128 x inner 6144 -> 每 block 48 个 delta-net head，映射 warp-per-head
- 验收（T7）：vs Zig 标量参考，fp32 相对容差 1e-4

## 3.6 K6 - GDN recurrent step（decode）

- warp-per-head：state[128,128] 常驻 smem/寄存器，单步 O(128x128) MAC
- 输出直写 SSM 池（fp32）；dt/gate 由 K7 预算好
- 验收（T7）：与 K5 单步等价；decode 段 <2ms/step/层组

## 3.7 K7 - 融合 epilogue

- 归并：RMSNorm、partial RoPE(64 dims,theta=1e7)、SiLU、gated-norm（GDN 输出归一）、可选采样
- 策略：每层出块后一次完成，避免独立小内核 launch 开销（graph 捕获后此优势部分被吸收，仍保留）
- 验收（T6）：数值 vs Zig 参考 1e-4；decode 端到端 epilogue 占比 <8%

## 3.8 K8 - conv1d（GDN 前置，conv_k=4）

- 状态滑窗 in smem；decode 单 token 路径与 K6 融合候选（先独立，T7 后合并决策）

## 3.9 K9 - lm_head GEMV

- vocab 15 万级 x hidden 5120，IQ4_NL/或 lm_head 常驻 fp16（待 GGUF 实测定）
- 与 K2 共享骨架；logits fp32 输出

## 3.10 K10 - 图捕获（decode 桶）

- cuStreamBeginCapture -> cuGraphExec：b=1/8/32/64 四桶；内核参数由 desc 表驱动
- SSM 池/KV 表指针常量化入图；换桶 = 换 graph（不做 graph 内参数修补）
- 验收（T10）：decode 尾延迟 -20%，CPU 占用 <15%

## 3.11 K11 - MoE grouped GEMM + router（Qwen4 槽位）

- 默认关闭；config `n_experts>1` 时启用
- router top-k -> 排序 -> grouped GEMM（ experts 分段 gather）
- 本轮只留接口与形状族定义，实现归 T16

## 3.12 sm_70 / sm_75 实现差异汇总

| 差异点 | sm_70 | sm_75 |
|---|---|---|
| mma 形状 | m8n8k4 f16 acc | m16n8k16 fp32 acc |
| 装载 | 手工 fragment 编排 | ldmatrix |
| K1 补偿 | split-K fp32 晋升 | 原生 fp32 累加 |
| 双缓冲 | 软件（均无 cp.async）| 软件 |
| int8 路径（K2/K9）| dp4a | dp4a + int8 TC 备选 |
| 模块产物 | compute_70 PTX（可 JIT 冒烟）+ sm_70 cubin | compute_75 PTX + sm_75 cubin |

R2：m8n8k4 在 sm_75 JIT 兼容性未知 -> T0 尾部 spike；失败则 sm_70 数值验证全部移至 V100 远端节点。
