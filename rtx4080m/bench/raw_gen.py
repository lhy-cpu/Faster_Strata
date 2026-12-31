#!/usr/bin/env python3
"""Run the engine directly (--serve stdin protocol) on a few prompts and print its stderr lines that match --grep.

    raw_gen.py BASE.json NAME:exe=...,ENV=V,xargs=... [--new 256] [--grep "decode timing|GPU stages"]
"""
import argparse, json, os, re, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_q4 import DECODE, drop_args, parse_arm  # noqa: E402
import acc_check  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("arm"); ap.add_argument("--new", type=int, default=256)
ap.add_argument("--grep", default="decode timing|GPU stages|generated")
ap.add_argument("--passes", type=int, default=1)
ap.add_argument("--wrap", default="", help="a command prefix for the engine, e.g. 'nsys profile -o out --cuda-graph-trace=node'")
ap.add_argument("--pp", type=int, default=0, help="also one prompt of N characters of the long test text first")
ap.add_argument("--text", type=Path, help="UTF-8 corpus used with --pp")
a = ap.parse_args()
if a.pp and not a.text:
    ap.error("--pp requires --text")
cfg = json.loads(Path(a.config).read_text())
name, exe, env_extra, xargs, drop, _ = parse_arm(a.arm)
tok = acc_check.tokenizer(cfg)
args = [x for x in drop_args(list(cfg["args"]), drop) if x != "--vision"] + xargs
env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
env.update(cfg.get("env") or {}); env.update(env_extra)
log = Path(tempfile.gettempdir()) / f"raw_{name}.log"
with open(log, "wb") as lf:
    p = subprocess.Popen(a.wrap.split() + [exe or cfg["exe"], "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=lf, text=True,
                         cwd=cfg.get("cwd"), env=env, bufsize=1)
    for line in p.stdout:
        if line.startswith("READY"):
            break
    work = [d for _ in range(a.passes) for d in DECODE]
    if a.pp:
        work = [("pp", a.text.read_text(encoding="utf-8", errors="ignore")[:a.pp] + "\n\nSummarize the text above in two sentences.")] + work
    for tag, prompt in work:
        ids = tok.encode(f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        p.stdin.write("GEN %d %s\n" % (a.new, ",".join(map(str, ids)))); p.stdin.flush()
        for line in p.stdout:
            if line.startswith("DONE"):
                print(tag, line.strip()); break
    p.stdin.write("QUIT\n"); p.stdin.flush(); p.wait(300)
for line in open(log, errors="ignore"):
    if re.search(a.grep, line):
        print(line.rstrip()[:900])
