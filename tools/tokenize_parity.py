#!/usr/bin/env python3
"""Tokenizer parity harness: runlet vs llama.cpp.

Modes:
  --gen-only        (re)generate golden .tokcpp files via llama-server, then exit
  (default)         ensure golden exists, run `runlet tokenize`, compare 1:1

Golden layout (JSON array of ids per line):
  src/tests/fixtures/prompts.tokcpp       for prompts.txt
  src/tests/fixtures/prompts_esc.tokcpp   for prompts_esc.txt (escaped lines)
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIX = os.path.join(ROOT, "src", "tests", "fixtures")
DEFAULT_SERVER = "/root/llama.cpp/build/bin/llama-server"
DEFAULT_VOCAB = "/root/models/Qwen3.8-27B-Cold-Fusion-GAIN-V1.1-NM-DAU-NEO-MAX-NEO-MTP-IQ4_NL.gguf"
DEFAULT_RUNLET = os.path.join(ROOT, "zig-out", "bin", "runlet")
PORT = 8923


def start_server(binary: str, model: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [binary, "-m", model, "--port", str(PORT), "-c", "512", "--no-webui", "-ngl", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{PORT}"
    for _ in range(200):
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            pass
        time.sleep(1.0)
    proc.send_signal(signal.SIGTERM)
    raise RuntimeError("llama-server failed to become healthy")


def tokenize_text(base: str, text: str) -> list[int]:
    body = json.dumps({"content": text, "add_special": False}).encode()
    req = urllib.request.Request(
        base + "/tokenize", data=body, headers={"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())["tokens"]
        except Exception:
            if attempt == 4:
                raise
            time.sleep(0.5)
    raise RuntimeError("unreachable")


def decode_esc(line: str) -> str:
    out, i = [], 0
    while i < len(line):
        c = line[i]
        if c == "\\" and i + 1 < len(line):
            n = line[i + 1]
            if n == "n": out.append("\n"); i += 2; continue
            if n == "r": out.append("\r"); i += 2; continue
            if n == "t": out.append("\t"); i += 2; continue
            if n == "\\": out.append("\\"); i += 2; continue
        out.append(c); i += 1
    return "".join(out)


def gen_golden(server_bin: str, vocab_model: str) -> None:
    proc = start_server(server_bin, vocab_model)
    base = f"http://127.0.0.1:{PORT}"
    try:
        for stem in ("prompts", "prompts_esc"):
            src = os.path.join(FIX, stem + ".txt")
            dst = os.path.join(FIX, stem + ".tokcpp")
            with open(src, encoding="utf-8") as f:
                lines = [l.rstrip("\n") for l in f]
            out = []
            for l in lines:
                text = decode_esc(l) if stem.endswith("_esc") else l
                out.append(json.dumps(tokenize_text(base, text), separators=(",", ":")))
            with open(dst, "w", encoding="utf-8") as f:
                f.write("\n".join(out) + "\n")
            print(f"golden: {len(out)} lines -> {dst}", file=sys.stderr)
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)


def run_runlet(runlet: str, model: str, stem: str) -> list[list[int]]:
    src = os.path.join(FIX, stem + ".txt")
    res = subprocess.run(
        [runlet, "tokenize", "--model", model, "--file", src]
        + (["--escape"] if stem.endswith("_esc") else []),
        capture_output=True, text=True, timeout=300)
    if res.returncode != 0:
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"runlet tokenize failed: rc={res.returncode}")
    return [json.loads(l) for l in res.stdout.splitlines()]


def compare(stem: str, model: str, golden: list[list[int]], got: list[list[int]]) -> int:
    mismatches = []
    with open(os.path.join(FIX, stem + ".txt"), encoding="utf-8") as f:
        lines = [l.rstrip("\n") for l in f]
    n_ok = 0
    for idx, (exp, act) in enumerate(zip(golden, got)):
        if exp == act:
            n_ok += 1
        elif len(mismatches) < 5:
            mismatches.append((idx, lines[idx], exp[:16], act[:16]))
    total = len(golden)
    print(f"[{stem}] {n_ok}/{total} lines identical", file=sys.stderr)
    for idx, text, exp, act in mismatches:
        print(f"  line {idx+1}: text={text!r}", file=sys.stderr)
        print(f"    llama: {exp}", file=sys.stderr)
        print(f"    runlet: {act}", file=sys.stderr)
    return total - n_ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_VOCAB, help="GGUF model for runlet tokenize")
    ap.add_argument("--server", default=DEFAULT_SERVER)
    ap.add_argument("--vocab-model", default=DEFAULT_VOCAB, help="GGUF for golden generation")
    ap.add_argument("--runlet", default=DEFAULT_RUNLET)
    ap.add_argument("--gen-only", action="store_true")
    ap.add_argument("--regen", action="store_true")
    args = ap.parse_args()

    golden_needed = args.gen_only or args.regen or not all(
        os.path.exists(os.path.join(FIX, s + ".tokcpp")) for s in ("prompts", "prompts_esc"))
    if golden_needed:
        gen_golden(args.server, args.vocab_model)
        if args.gen_only:
            return 0

    goldens = {}
    for stem in ("prompts", "prompts_esc"):
        with open(os.path.join(FIX, stem + ".tokcpp"), encoding="utf-8") as f:
            goldens[stem] = [json.loads(l) for l in f]

    total_bad = 0
    total_lines = 0
    for stem in ("prompts", "prompts_esc"):
        got = run_runlet(args.runlet, args.model, stem)
        bad = compare(stem, args.model, goldens[stem], got)
        total_bad += bad
        total_lines += len(goldens[stem])

    print(f"total: {total_lines - total_bad}/{total_lines} identical "
          f"({100.0 * (total_lines - total_bad) / total_lines:.2f}%)", file=sys.stderr)
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
