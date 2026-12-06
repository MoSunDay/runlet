#!/usr/bin/env python3
"""Generate src/tokenizer/unicode_tables.bin from llama.cpp unicode-data.cpp.

The binary blob is @embedFile'd by src/tokenizer/unicode.zig and provides
exactly what the qwen35 pre-tokenizer needs from llama.cpp:

  * unicode_ranges_flags  -> codepoint -> category flags (LLAMA category bits)
  * unicode_set_whitespace -> ORs the WHITESPACE (0x0100) bit into the flags
  * unicode_map_lowercase -> unicode_tolower() binary-search table

Layout (all little-endian):
  magic "UFL1" | u32 n_ranges | { u32 start, u16 flags }[n_ranges]
  u32 n_ws     | u32 cp[n_ws]
  u32 n_lower  | { u32 src, u32 dst }[n_lower]

`--check` additionally compares the category bits against Python's
unicodedata for every codepoint (report only; the C++ table is the truth).
"""
import argparse
import os
import re
import struct
import sys
import unicodedata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SRC = "/root/llama.cpp/src/unicode-data.cpp"
DEFAULT_OUT = os.path.join(ROOT, "src", "tokenizer", "unicode_tables.bin")

MAGIC = b"UFL1"
MAX_CODEPOINTS = 0x110000
UNDEFINED, NUMBER, LETTER, SEPARATOR, MARK, PUNCT, SYMBOL, CONTROL = 1, 2, 4, 8, 0x10, 0x20, 0x40, 0x80
WHITESPACE = 0x0100
PY_CAT_FLAGS = {"Lu": LETTER, "Ll": LETTER, "Lt": LETTER, "Lm": LETTER, "Lo": LETTER,
                "Nd": NUMBER, "Nl": NUMBER, "No": NUMBER, "Mn": MARK, "Mc": MARK, "Me": MARK,
                "Zs": SEPARATOR, "Zl": SEPARATOR, "Zp": SEPARATOR, "Pc": PUNCT, "Pd": PUNCT,
                "Ps": PUNCT, "Pe": PUNCT, "Pi": PUNCT, "Pf": PUNCT, "Po": PUNCT,
                "Sm": SYMBOL, "Sc": SYMBOL, "Sk": SYMBOL, "So": SYMBOL,
                "Cc": CONTROL, "Cf": CONTROL, "Co": CONTROL, "Cs": CONTROL, "Cn": UNDEFINED}


def section(src: str, name: str) -> str:
    start = src.index(name)
    return src[start:src.index("};", start)]


def parse_ranges(src: str) -> list[tuple[int, int]]:
    body = section(src, "unicode_ranges_flags")
    ents = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{(0x[0-9A-Fa-f]+),\s*(0x[0-9A-Fa-f]+)\}", body)]
    assert ents[0][0] == 0 and ents[-1][0] == MAX_CODEPOINTS, "range table sentinels"
    assert all(ents[i][0] < ents[i + 1][0] for i in range(len(ents) - 1)), "ranges must ascend"
    return ents


def parse_ws(src: str) -> list[int]:
    return [int(v, 16) for v in re.findall(r"0x[0-9A-Fa-f]+", section(src, "unicode_set_whitespace"))]


def parse_lower(src: str) -> list[tuple[int, int]]:
    body = section(src, "unicode_map_lowercase")
    pairs = [(int(a, 16), int(b, 16)) for a, b in re.findall(r"\{(0x[0-9A-Fa-f]+),\s*(0x[0-9A-Fa-f]+)\}", body)]
    srcs = [p[0] for p in pairs]
    assert srcs == sorted(srcs) and len(set(srcs)) == len(srcs), "lowercase map must be sorted/unique"
    return pairs


def build_flags(ranges: list[tuple[int, int]], ws: list[int]) -> list[int]:
    """Per-codepoint flags exactly as llama.cpp's unicode_cpt_flags_array() builds them."""
    flags = [UNDEFINED] * MAX_CODEPOINTS
    for i in range(1, len(ranges)):
        start, fl = ranges[i - 1]
        for cp in range(start, ranges[i][0]):
            flags[cp] = fl
    for cp in ws:
        # separators (Zs) or C0/C1 controls (\t \n \v \f \r \x85); never letters etc.
        assert flags[cp] & 0xFF in (SEPARATOR, CONTROL), f"whitespace {cp:#x} category surprise"
        flags[cp] |= WHITESPACE
    return flags


def collapse(flags: list[int]) -> list[tuple[int, int]]:
    out = [(0, flags[0])]
    for cp in range(1, MAX_CODEPOINTS):
        if flags[cp] != flags[cp - 1]:
            out.append((cp, flags[cp]))
    out.append((MAX_CODEPOINTS, 0))  # sentinel, like unicode_ranges_flags
    return out


def write_blob(path: str, ranges: list[tuple[int, int]], ws: list[int], lower: list[tuple[int, int]]) -> None:
    data = bytearray(MAGIC)
    data += struct.pack("<I", len(ranges))
    for start, fl in ranges:
        data += struct.pack("<IH", start, fl)
    data += struct.pack("<I", len(ws))
    for cp in ws:
        data += struct.pack("<I", cp)
    data += struct.pack("<I", len(lower))
    for s, d in lower:
        data += struct.pack("<II", s, d)
    with open(path, "wb") as f:
        f.write(data)
    print(f"wrote {path}: {len(data)} bytes, {len(ranges)} ranges, {len(ws)} ws, {len(lower)} lower")


def check(flags: list[int], lower: list[tuple[int, int]]) -> None:
    """Report-only cross-check against Python's unicodedata (different Unicode versions differ)."""
    lower_map = dict(lower)
    diff_cat = diff_ws = diff_lower = 0
    first = []
    for cp in range(MAX_CODEPOINTS):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)
        cat = unicodedata.category(ch)
        exp = PY_CAT_FLAGS[cat]
        got = flags[cp] & 0xFF or UNDEFINED
        if exp != got:
            diff_cat += 1
            if len(first) < 10:
                first.append((cp, cat, got))
        if bool(flags[cp] & WHITESPACE) != (cat == "Zs" or ch in "\t\n\v\f\r\x85"):
            diff_ws += 1
        if lower_map.get(cp, cp) != (ord(ch.lower()) if len(ch.lower()) == 1 else cp):
            diff_lower += 1
    print(f"unicodedata {unicodedata.unidata_version}: category diffs={diff_cat}, "
          f"whitespace diffs={diff_ws}, tolower diffs={diff_lower} (report only)")
    for cp, cat, got in first:
        print(f"  e.g. U+{cp:04X} py={cat} cpp-flags={got:#x}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--check", action="store_true", help="cross-check against unicodedata")
    args = ap.parse_args()
    with open(args.src, encoding="utf-8") as f:
        src = f.read()
    ranges, ws, lower = parse_ranges(src), parse_ws(src), parse_lower(src)
    flags = build_flags(ranges, ws)
    write_blob(args.out, collapse(flags), ws, lower)
    if args.check:
        check(flags, lower)
    return 0


if __name__ == "__main__":
    sys.exit(main())
