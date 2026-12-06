# 07 - 第一轮交付报告（T2 + T3）

日期：2026-12-06。范围：T2 构建管线 + T3a GGUF 解析 + T3b Qwen35 tokenizer。

## 7.1 环境（实测）

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 2080 Ti, 22004 MiB（cuDeviceTotalMem, 二进制 MiB）|
| 驱动 | 565.77（cuDriverGetVersion = 12070，即 CUDA 12.7 API 级别）|
| ptxas | /usr/local/cuda-12.8/bin/ptxas（build.zig `-Dptxas=` 可覆盖）|
| zig | 0.16.0 |
| 模型 | Qwen3.8-27B ... IQ4_NL.gguf，17,753,101,824 B（16.53 GiB）|

## 7.2 交付物

- T2：`zig build ptx`（ptxas -> `src/cuda/gen/{sm75,sm70}/hello.cubin`，另拷贝 sm_70 PTX 文本进模块根供 `@embedFile`）；driver-API 绑定 `src/cuda/{dyn,types,context,kernel}.zig`（dlopen libcuda.so.1，零 cudart/nvrtc）；`src/smoke.zig` 双路径 vector_add。
- T3a：`src/gguf/{types,values,cursor,reader,mmap,model,builder}.zig` + `runlet inspect`。
- T3b：`src/tokenizer/{unicode,vocab,pretokenize,bpe,tokenizer}.zig`（内嵌 `unicode_tables.bin` 25KB 范围表）+ `runlet tokenize`。
- 测试：`src/tests/{gguf,vocab,tokenizer,parity}_test.zig`，黄金集 1200+1200 行（`tools/gen_prompts.py` 生成，llama-server /tokenize 产 `.tokcpp`）。
- 工具：`tools/gen_unicode.py`（unicode-data.cpp -> bin）、`tools/tokenize_parity.py`（对拍 harness）。

## 7.3 DoD 实测

```
$ zig build test                                    # 22 tests pass（含 2400 行 parity 测试）
$ zig build smoke
device: NVIDIA GeForce RTX 2080 Ti (cc 7.5, 22004 MiB, driver 12070)
PASS cubin sm_75
PASS ptx-jit compute_70
smoke: all paths passed
$ ./zig-out/bin/runlet inspect <model>              # 48 ms，866 tensors，事实全对（见 7.4）
$ ./zig-out/bin/runlet tokenize --model <model> "你好，world! 123"
[109266,3709,14194,0,220,16,17,18]                  # 与 llama-server /tokenize 逐 token 一致
$ python3 tools/tokenize_parity.py --model <model>
[prompts] 1200/1200 lines identical
[prompts_esc] 1200/1200 lines identical
total: 2400/2400 identical (100.00%)                # 对拍 100%，runlet 侧 <1s
$ ldd zig-out/bin/runlet | grep -E 'cudart|nvrtc'   # 无输出；仅 libm/libc
$ rm -rf .zig-cache zig-out && time zig build       # 1.7s（冷缓存全量）
```

## 7.4 模型事实核对（inspect 实测）

- arch qwen35，866 tensors，43 KV，alignment 32；data 段 offset 10,995,200（0xA7C600）。
- block_count 65（blk.0..64，blk.64 含 nextn MTP 层：eh_proj/enorm）；ctx 262144；hidden 5120；24Q/4KV；key/value_length 256；rope.dimension_count 64 + `rope.dimension_sections = [11,11,10,0]`（部分维度 RoPE，mrope 风格）；full_attention_interval 4；nextn_predict_layers 1。
- SSM/GDN 字段：ssm.conv_kernel 4、state_size 128、group_count 16、time_step_rank 48、inner_size 6144。
- 量化分布：iq4_nl 433（12.06 GiB）、q5_K 64（1.67 GiB）、q8_0 8（430 MiB）、f32 360（10 MiB）、bf16 1（output.weight 2.37 GiB 独立放置）。
- tokenizer：gpt2（byte-level BPE）、pre=qwen35、tokens 248320、merges 247587、eos 248046、bos/pad 248044。

## 7.5 偏差与关键发现

1. **vocab-only gguf 在本 llama.cpp 构建加载失败**（"missing tensor token_embd.weight"）；黄金集改由真实模型 + `llama-server /tokenize`（add_special=false）生成，冷启动 ~52s。
2. **`-arch=compute_70` 的 ptxas 不产出文件**（纯校验模式）；sm_70 产物校验改为 `-arch=sm_70` 真 cubin（V100 SASS 产物级检查），运行时 JIT 输入仍是 sm_70 PTX 文本。
3. **exe 需要 `.link_libc = true`**：纯静态链接时 std.DynLib 走内置 ELF 加载器，无法解析 libcuda 的 DT_NEEDED；启用 libc 后走真 dlopen。cudart/nvrtc 仍未链接。
4. **libcuda 符号带 `_v2` 后缀**（cuCtxCreate_v2 等；CamelCase V2 仅是 cuda.h 宏）。
5. zig 0.16 API 漂移实录（R7）：`main(std.process.Init)` 新签名、`std.Io.File.Writer.interface`、`std.fs.cwd` 移除（build.zig 改用 mkdir 步骤）、`callconv(.c)`、HashMap/ArrayList unmanaged 化。
6. `@embedFile` 相对源文件且不可逃出模块根 -> 生成 cubin/PTX 放 `src/cuda/gen/`（gitignored）。
7. qwen35 预分词 regex 实测要点：contraction 大小写不敏感（'S/'Re/'LL 均命中）、`\p{N}` 单数字切分（无 {1,3} 合并）、`(?!\S)` 尾部空白、`[\r\n]*` 归属标点段。

## 7.6 范围外（按规划顺延）

T4 参考前向（第二轮）、K1-K11 内核、paged KV/批调度/HTTP/offload/MTP、sm_70 实机验证（T8 远端）。

## 7.7 第二轮预告

T4：Zig fp32 单序列参考前向（GEMV + GQA attention + GDN scan/step），对拍 llama.cpp：贪心 200x256 top1>=99%、KL64<=1e-3；顺带产 q5_K/q8_0 dequant（inspect 已核出 64 层 q5_K 与全部 iq4_nl 布局）。
