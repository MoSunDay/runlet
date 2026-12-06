# 05 - 构建管线 / 验证体系 / HTTP API / 部署

## 5.1 构建管线（build.zig）

```
kernels/ptx/sm75/*.ptx --ptxas(-arch=sm_75)--> *.cubin --@embedFile--> zig 二进制
kernels/ptx/sm70/*.ptx --ptxas(-arch=sm_70)--> *.cubin --@embedFile--> zig 二进制
```

- zig 0.16.0 锁定（R7）；ptxas 从 `/usr/local/cuda-12.8/bin/ptxas` 显式路径调用（不入 PATH 假设）
- 二进制自包含：运行期 dlopen libcuda.so -> driver API，零 CUDA runtime 依赖
- 单测：`zig build test`；内核 smoke：`zig build smoke`（加载 cubin 跑最小输入）

## 5.2 验证体系（生产等价）

数值（对拍 /root/llama.cpp，唯一真值源）：
- tokenizer：100% token 一致（T3）
- 前向：贪心 200 prompt x 256 token，top1 一致率 >=99%，KL64 <=1e-3（T4）
- GDN 内核：vs Zig 标量参考，fp32 相对 1e-4（T7）
- V100 与 2080Ti 同一套阈值（T8）

性能（全部 >= llama.cpp 同卡基线）：
- decode b=1 屋顶 85%：2080Ti >=26-30 tok/s，V100 >=40+
- MTP 有效 >=1.7x；prefill >=1000(2080Ti)/800(V100) tok/s
- b=32 聚合吞吐 >= b=1 x8；TTFT@1K <=1.3s(2080Ti)/0.8s(V100)
- **offload 基准（T17）**：GPU 池满负载并发下，p99 decode 增幅 <=10%；promote 命中路径 TTFT 可观测下降

带宽/屋顶实测工具（T14 前置）：
- DRAM 读带宽、PCIe D2H/H2D 双向、GDN state 读写、mmq 形状族单核 bench -> BENCH.md 入库

行为：
- OpenAI SDK 真实流式对话、并发 64、断流重连
- KV 前缀命中验证：TTFT 下降可观测（radix 命中率打点）

红线：任一 parity 失败或浸泡泄漏 -> 阻断发布。

## 5.3 HTTP API（OpenAI 兼容）

- `POST /v1/chat/completions`（stream=true/false，SSE 分帧；断线安全：半帧丢弃 + 客户端重连幂等）
- `POST /v1/completions`
- `GET /health`；`GET /metrics`（tokens/s、TTFT、KV 池水位、offload 迁移计数、radix 命中率）
- 非目标：embeddings / images / functions-call 复杂语义（先最小集）

## 5.4 部署

| 目标 | 方式 |
|---|---|
| 2080 Ti 本机 | 直接运行，模型 /root/models/（mmap）|
| V100 远端节点 | ssh/rsync 部署 + 17.75GB 模型传输（ssh 信息 gating，见 06 T8）|
| 产物形态 | 单二进制（cubin 内嵌）+ 模型文件，无运行时依赖 |

## 5.5 仓库纪律

- 新文件 <=400 行；迭代文件 <=800 行；超限按职责拆子目录
- 禁 class（纯函数式）；禁敏感数据（模型路径/远端地址除外，均为本机非密信息）
- 每阶段任务完成 -> 一次 commit + push（main）
