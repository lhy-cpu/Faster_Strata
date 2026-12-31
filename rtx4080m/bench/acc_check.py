#!/usr/bin/env python3
"""Accuracy check on FIXED human-written text (teacher forcing), through the real decode windows: no engine writes the text.

    acc_check.py BASE.json NAME:exe=/path,ENV=V[,xargs=--a;1][,drop=--flag] ... [--items 24] [--prompt 384] [--forced 192]

Every item is a cut of a document (Chinese prose, English technical prose, Python and C++ source from this tree): the first --prompt tokens
are the prompt, the next --forced tokens are forced as the continuation (STRATA_FOLLOW: the verify windows take the forced token in place of the
argmax, so a drafter's guesses are accepted exactly when they match it), and the engine writes the FP32 head's log-probabilities of every
position (STRATA_FOLLOW_LOGPOS).  Per arm: mean negative log-likelihood of the text (nats per token; lower is better), top-1 accuracy (the
model's argmax is the text's next token) and, against the first arm, the share of positions with the same argmax and the mean |delta logp|.
The same engine run twice gives the noise floor (a stock arm named twice).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench_q4 import REPO, drop_args, parse_arm  # noqa: E402

SRC = Path(os.environ.get("ACC_SRC") or REPO)
DOCS = [  # (kind, path): human-written text only
    ("zh", SRC / "docs/lang/README.zh-CN.md"),
    ("zh", SRC / "docs/hy4-flash/README.zh-CN.md"),
    ("en", SRC / "docs/HOW_IT_WORKS.md"),
    ("en", SRC / "docs/DETAILS.md"),
    ("py", SRC / "terminal/tools/strata_tokenizer.py"),
    ("py", SRC / "terminal/serve/server.py"),
    ("cpp", SRC / "engine/src/core/session.cpp"),
]
LONG_DOCS = [("long-en", SRC / "docs/DETAILS.md"), ("long-py", SRC / "terminal/serve/server.py"),
             ("long-cpp", SRC / "engine/src/program/generate.cpp")]
LONG_PROMPT, LONG_FORCED = 12288, 128   # three prompt chunks at --prefill 4096, two at 8192: the prompt path's chunking is part of the test
DROP_FLAGS = {"--vision"}


def tokenizer(cfg):
    sys.path.insert(0, str(SRC / "terminal/tools"))
    import strata_tokenizer as ST
    return ST.Tokenizer.from_gguf(cfg["args"][cfg["args"].index("--native") + 1])   # the model file's own tokenizer metadata (pre qwen4)


def build_set(cfg, n_items, n_prompt, n_forced, path):
    if path.is_file():
        return json.loads(path.read_text())
    tok = tokenizer(cfg)
    rng = random.Random(4080)
    per = max(1, n_items // len(DOCS))
    items = []
    for kind, doc in DOCS:
        ids = tok.encode(doc.read_text(errors="ignore"))
        need = n_prompt + n_forced
        for j in range(per):
            if len(ids) < need + 1:
                break
            off = rng.randrange(0, len(ids) - need)
            items.append({"id": f"{kind}-{doc.parent.name}-{doc.name}-{j}", "kind": kind, "prompt": ids[off:off + n_prompt],
                          "cont": ids[off + n_prompt:off + need]})
    for kind, doc in LONG_DOCS:
        ids = tok.encode(doc.read_text(errors="ignore"))
        need = LONG_PROMPT + LONG_FORCED
        if len(ids) > need + 1:
            off = rng.randrange(0, len(ids) - need)
            items.append({"id": f"{kind}-{doc.name}", "kind": kind, "prompt": ids[off:off + LONG_PROMPT], "cont": ids[off + LONG_PROMPT:off + need]})
    path.write_text(json.dumps({"items": items}))
    return {"items": items}


def run_arm(cfg, name, exe, env_extra, xargs, drop, items, workdir):
    out = workdir / f"acc_{name}.tsv"
    follow = workdir / f"acc_{name}.follow.txt"
    out.unlink(missing_ok=True)
    follow.write_text("".join(",".join(map(str, it["cont"])) + "\n" for it in items))
    args = [a for a in drop_args(list(cfg["args"]), drop + ["--prompt-cache"]) if a not in DROP_FLAGS] + ["--prompt-cache", "0"] + xargs
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env.update(cfg.get("env") or {})
    env.update(env_extra)
    env.update({"STRATA_FOLLOW": str(follow), "STRATA_FOLLOW_LOGPOS": str(out), "STRATA_LOGPOS_TOPK": "2"})
    log = open(workdir / f"acc_{name}.engine.log", "wb")
    p = subprocess.Popen([exe or cfg["exe"], "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True,
                         cwd=cfg.get("cwd"), env=env, bufsize=1, start_new_session=True)
    spans = []
    try:
        for line in p.stdout:
            if line.startswith("READY"):
                break
        else:
            raise SystemExit(f"{name}: the engine ended before READY ({log.name})")
        for it in items:
            n0 = sum(1 for _ in open(out)) if out.exists() else 0
            p.stdin.write("GEN %d %s\n" % (len(it["cont"]), ",".join(map(str, it["prompt"]))))
            p.stdin.flush()
            for line in p.stdout:
                if line.startswith("DONE"):
                    break
                if line.startswith("ERR"):
                    raise SystemExit(f"{name}: engine: {line.strip()}")
            n1 = sum(1 for _ in open(out))
            spans.append((n0, n1))
    finally:
        try:
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.wait(timeout=300)
        except Exception:
            p.kill()
        log.close()
    lines = open(out).read().splitlines()
    res = {}
    for it, (a, b) in zip(items, spans):
        P, ids = len(it["prompt"]), it["prompt"] + it["cont"]
        rows = {}
        for ln in lines[a:b]:
            f = ln.split("\t")
            pos, tgt = int(f[0]), int(f[1])
            if pos < P - 1 or pos + 1 >= len(ids) or ids[pos + 1] != tgt:
                continue
            rows[pos] = (float(f[2]), int(f[3]))   # logp(text token), argmax
        res[it["id"]] = rows
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--items", type=int, default=24)
    ap.add_argument("--prompt", type=int, default=384)
    ap.add_argument("--forced", type=int, default=192)
    ap.add_argument("--set", default=str(HERE / "acc_set.json"))
    ap.add_argument("--json", default="")
    ap.add_argument("--short-text", type=Path, help="additional prose source for short samples")
    ap.add_argument("--long-text", type=Path, help="additional prose source for long samples")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.short_text:
        DOCS.insert(0, ("zh", a.short_text))
    if a.long_text:
        LONG_DOCS.append(("long-rec", a.long_text))
    items = build_set(cfg, a.items, a.prompt, a.forced, Path(a.set))["items"]
    work = Path(tempfile.gettempdir())
    arms = [parse_arm(s) for s in a.arms]
    results = {}
    for name, exe, env, xargs, drop, cfgk in arms:
        own = json.loads(Path(cfgk["__conf__"]).read_text()) if "__conf__" in cfgk else cfg
        results[name] = run_arm(own, name, exe, env, xargs, drop, items, work)
        print(f"{name}: scored {sum(len(r) for r in results[name].values())} positions", flush=True)
    ref = arms[0][0]
    summary = {}
    print(f"\n{'arm':10s} {'positions':>9s} {'NLL nats/tok':>13s} {'top-1 acc':>10s} {'same argmax':>12s} {'mean|dlogp|':>12s}   per kind NLL")
    for name, *_ in arms:
        R, Q = results[name], results[ref]
        nll, top1, n, same, dl, nb = 0.0, 0, 0, 0, 0.0, 0
        kinds: dict = {}
        for it in items:
            iid = it["id"]
            rows = R.get(iid, {})
            for pos, (lp, am) in rows.items():
                tgt = (it["prompt"] + it["cont"])[pos + 1]
                nll -= lp
                top1 += am == tgt
                n += 1
                k = kinds.setdefault(it["kind"], [0.0, 0])
                k[0] -= lp
                k[1] += 1
                if pos in Q.get(iid, {}):
                    same += Q[iid][pos][1] == am
                    dl += abs(Q[iid][pos][0] - lp)
                    nb += 1
        s = {"positions": n, "nll": nll / max(n, 1), "top1": top1 / max(n, 1), "same_argmax": same / max(nb, 1),
             "mean_abs_dlogp": dl / max(nb, 1), "kinds": {k: v[0] / v[1] for k, v in kinds.items()}}
        summary[name] = s
        print(f"{name:10s} {n:9d} {s['nll']:13.5f} {100 * s['top1']:9.2f}% {100 * s['same_argmax']:11.2f}% {s['mean_abs_dlogp']:12.5f}   "
              + " ".join(f"{k} {v:.4f}" for k, v in sorted(s["kinds"].items())))
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
