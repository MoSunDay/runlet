#!/usr/bin/env python3
"""Generate the round-1 tokenizer parity prompt set (>=1000 lines).

Output:
  src/tests/fixtures/prompts.txt       raw lines (no embedded \n or \r)
  src/tests/fixtures/prompts_esc.txt   escaped lines (\n \r \t \\ decoded by both sides)
"""
import os
import random
import sys

random.seed(20261206)

CONTRACTIONS = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d",
                "'S", "'T", "'Re", "'RE", "'LL", "'VE", "'D", "'Ll"]
ZH = [
    "你好，世界！这是一段中文测试文本。",
    "单机单卡极致推理引擎：手写 PTX 与 SASS 内核。",
    "分页注意力、连续批处理、投机解码与分层 KV 缓存。",
    "混合精度 GEMM：IQ4_NL 量化 + dp4a 与 fp16 张量核心双路径。",
    "空格 测试：中文 与 English 混排 以及 1234567890 数字。",
    "标点全角测试：「引号」『书名号』、顿号、冒号：分号；问号？叹号！",
    "长句测试：大语言模型的推理性能主要受显存带宽与内核实现质量的限制，而量化是降低显存占用的关键手段之一。",
]
EN = [
    "The quick brown fox jumps over the lazy dog.",
    "Don't stop; it's Peter's and they're all we've got. I'd go, you'll see.",
    "Quoting 'this' and 'THAT' plus I'M HERE, SHE'D KNOW, WE'LL WIN, IT'S FINE.",
    "MixedCase contraction: o'clock, rock 'n' roll, y'all, ma'am.",
    "A sentence with  numbers 1 22 333 4444 55555 and 12345678901234567890.",
    "Punctuation: (parenthesis) [brackets] {braces} <angles> @at #hash $dollar %pct ^caret &amp *star.",
    "Tabs\tand    multiple   spaces  everywhere.   ",
    "   Leading whitespace with trailing:  ",
    "URL test: https://example.com/path?q=runlet&v=0.1#frag",
    "Email: someone@example.com; IPv6: ::1; IPv4: 10.0.0.1",
]
CODE = [
    "def add(a, b): return a + b",
    "fn main() !void { const x: u32 = 42; }",
    "for (int i = 0; i < n; ++i) { c[i] = a[i] + b[i]; }",
    "if (x >= 0 && y <= 10) z = a | b ^ c; else z = ~a;",
    "#include <stdio.h>\nint main() { printf(\"hi\\n\"); return 0; }",
    "    indented code with 4 spaces and\tone tab then 2  spaces",
    "a=b+c*d/e-f%g; h<<=2; i>>=1; j&=k; l|=m; n^=o; p~=q;",
    "SELECT * FROM users WHERE id=123 AND name LIKE '%q%';",
]
EMOJI = [
    "emoji: \U0001f600\U0001f601\U0001f602\U0001f914\U0001f680",
    "ZWJ family: \U0001f468\u200d\U0001f469\u200d\U0001f466\u200d\U0001f466",
    "skin tone: \U0001f44d\U0001f3fb \U0001f44d\U0001f3fd \U0001f9d1\U0001f3ff",
    "flags: \U0001f1e8\U0001f1f3 \U0001f1fa\U0001f1f8 \U0001f1ef\U0001f1f5",
    "keycap: 1\ufe0f\u20e3 #\ufe0f\u20e3 mixed with \u00e9\u0301 combining",
    "symbols: \u2764\ufe0f \u26bd \U0001f3b5 \u00a9 \u00ae \u2122",
]
I18N = [
    "Russian: \u0421\u0438\u043d\u0438\u0439 \u0442\u0440\u0430\u043a\u0442\u043e\u0440, 12345, \u0435\u0436\u0438\u043a",
    "Greek: \u03ba\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1 \u03ba\u03cc\u03c3\u03bc\u03b5",
    "Japanese: \u30ab\u30bf\u30ab\u30ca\u3068\u3072\u3089\u304c\u306a\u3001\u6f22\u5b57\u306e\u6df7\u5728\u3002",
    "Korean: \ud55c\uad6d\uc5b4 \uc5f0\uc2b5\uc785\ub2c8\ub2e4 123",
    "Arabic: \u0627\u0644\u0633\u0644\u0627\u0645 \u0639\u0644\u064a\u0643\u0645 42",
    "Hebrew: \u05e9\u05dc\u05d5\u05dd \u05e2\u05d5\u05dc\u05dd 7",
    "Devanagari: \u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e",
    "Thai: \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e48\u0e04\u0e23\u0e31\u0e1a",
    "Fullwidth: \uff21\uff22\uff33 \uff11\uff12\uff13 \uff4a\uff4b",
    "Combining marks: a\u0301 e\u0302 i\u0308 o\u0303 u\u0346 x\u0327",
]
BOUNDARY = [
    "underscore_between_words: foo_bar baz_qux_42",
    "digits_adjacent_letters: abc123def456ghi789",
    "single digits: 1 2 3 4 5 6 7 8 9 0",
    "mixed run: a1b2c3 d4e5f6 _7_8_9_",
    "decimal floats: 3.14159 2.71828 0.5 .5 5.",
    "dates/times: 2026-12-06 14:23:59 2026/12/06",
    "apostrophe edges: '' ''' '''s' 'll' 'd' 've'",
    "contract lookahead: don'tyou we'llsee I'dgo it'sS he'sT",
    "whitespace+letters: ' a', 'a ', ' a a ', 'a  b'",
    "no-break space: a\u00a0b \u2003c\u2009d",
]
MISC = [
    "JSON: {\"key\": \"value\", \"n\": 42, \"arr\": [1, 2, 3]}",
    "XML: <tag attr='v'>text</tag>",
    "SQL injection-ish: '; DROP TABLE users; --",
    "math: x\u00b2 + y\u00b2 = z\u00b2; \u2211a\u1d62 \u2200x \u2203y \u2264 \u2265 \u2260",
    "money: \u00245,000 \u20ac99 \u00a3100 \u00a5123",
    "chemistry: H2O CO2 C6H12O6 NaCl+",
    "version: v1.2.3-beta+build.12345",
    "path: /usr/local/cuda-12.8/bin/ptxas -arch=sm_75 -o hello.cubin",
]

def main() -> int:
    out_dir = os.path.join(os.path.dirname(__file__), "..", "src", "tests", "fixtures")
    os.makedirs(out_dir, exist_ok=True)
    raw_path = os.path.join(out_dir, "prompts.txt")
    esc_path = os.path.join(out_dir, "prompts_esc.txt")

    pool = []
    def add(s: str) -> None:
        pool.append(s)
    for s in ZH: add(s)
    for s in EN: add(s)
    for s in CODE: add(s)
    for s in EMOJI: add(s)
    for s in I18N: add(s)
    for s in BOUNDARY: add(s)
    for s in MISC: add(s)

    raw_lines: list[str] = []
    esc_lines: list[str] = []
    target = 1200
    i = 0
    while len(raw_lines) < target:
        base = pool[i % len(pool)]
        # deterministic variations
        v = (i // len(pool)) % 6
        s = base
        if v == 1: s = base + "  "   # trailing spaces
        elif v == 2: s = " " + base  # leading space
        elif v == 3: s = base + " " + CONTRACTIONS[i % len(CONTRACTIONS)]
        elif v == 4: s = base + " 123" + str(i % 10) * 3
        elif v == 5: s = base.upper() if base != base.upper() else base.lower()
        raw_lines.append(s.replace("\\", "").replace("\n", " ").replace("\r", " "))
        # escaped variant with embedded control chars
        e = pool[(i * 7 + 3) % len(pool)]
        kind = i % 8
        if kind == 0: e = e + "\n下一行"
        elif kind == 1: e = "头一行\n" + e
        elif kind == 2: e = e + "\r\n" + e[::-1][:20]
        elif kind == 3: e = e + "\r tail"
        elif kind == 4: e = "a\n\n\nb" + e
        elif kind == 5: e = e + "   \n  next"
        elif kind == 6: e = "\n"
        else: e = e.replace("\t", "") + "\t\tend"
        esc_lines.append(e.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"))
        i += 1

    with open(raw_path, "w", encoding="utf-8") as f:
        f.write("\n".join(raw_lines) + "\n")
    with open(esc_path, "w", encoding="utf-8") as f:
        f.write("\n".join(esc_lines) + "\n")
    print(f"raw: {len(raw_lines)} lines -> {raw_path}")
    print(f"esc: {len(esc_lines)} lines -> {esc_path}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
