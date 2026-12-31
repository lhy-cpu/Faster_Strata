#!/usr/bin/env python3
"""A/B benchmark of Strata engines serving Qwen4 or Gyro-S.

    bench_q4.py BASE.json NAME:exe=/path,ENV=V[,xargs=--a;1;--b;2][,drop=--flag][,cfg.KEY=V|a;b] ... [--rounds 2] [--out results.jsonl]

Each arm starts the selected Strata server once per round with the arm's engine, environment and extra arguments.
It sends four fixed greedy decode requests (thinking off) and fresh long prompts cut at a per-round offset
from the text corpus supplied with --text. It reports the engine's own timings.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

DECODE = (
    ("chat", "Explain in three paragraphs how a refrigerator moves heat from inside to outside."),
    ("code", "Write a Python function that merges two sorted lists into one sorted list, with a docstring and three pytest tests."),
    ("zh", "用中文写一篇约六百字的短文，介绍长江三峡工程的建设背景、主要作用和争议。"),
    ("json", "Return a JSON array of 8 objects describing fictional books, each with title, author, year, genre and a one-sentence summary. Output only JSON."),
)
PREFILL = (("pp4k", 12_000), ("pp16k", 48_000), ("pp32k", 96_000))   # characters of text (~3 chars per token here)
LONG = (("pp128k", 390_000),)                                             # --long: ~128K tokens, then 128 tokens of decode at that depth


def post(port: int, content: str, max_tokens: int) -> dict:
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 900) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                if r.status == 200:
                    post(port, "Say hi.", 8)
                    # the laptop GPU takes ~4 s to climb from ~1 GHz to its boost clock: ~5 s of decode first, so the first measured request is not the slow one
                    post(port, "Write the numbers from one to two hundred in English words, separated by commas.", 700)
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError("server not ready")


def parse_arm(spec: str):
    name, _, kv = spec.partition(":")
    env, exe, xargs, drop, cfgk = {}, None, [], [], {}
    for item in filter(None, kv.split(",")):
        k, _, v = item.partition("=")
        if k == "exe":
            exe = v
        elif k == "xargs":
            xargs = v.split(";")
        elif k == "drop":
            drop = v.split(";")
        elif k == "conf":                        # a whole run config of its own for this arm (the base config is not used)
            cfgk["__conf__"] = v
        elif k.startswith("cfg."):
            cfgk[k[4:]] = v.split(";") if ";" in v else int(v) if v.isdigit() else {"true": True, "false": False}.get(v, v)   # a;b;c: a list (user_args)
        else:
            env[k] = v
    return name, exe, env, xargs, drop, cfgk


def drop_args(args: list[str], drop: list[str]) -> list[str]:
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a in drop:
            nxt = args[i + 1] if i + 1 < len(args) else None
            i += 2 if nxt is not None and not nxt.startswith("--") else 1
            continue
        out.append(a)
        i += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--out", default="results.jsonl")
    ap.add_argument("--only", default="", help="comma list of request tags to run")
    ap.add_argument("--long", action="store_true", help="also a ~128K-token prompt")
    ap.add_argument("--long-chars", type=int, default=0, help="--long: this many characters instead (~3 per token; 760000 is ~250K tokens)")
    ap.add_argument("--terminal", type=Path, default=os.environ.get("BQ4_TERMINAL") or REPO / "terminal",
                    help="Terminal directory containing serve/server.py")
    ap.add_argument("--python", default=os.environ.get("BQ4_PYTHON") or sys.executable,
                    help="interpreter with the chosen Terminal’s Python dependencies")
    ap.add_argument("--text", type=Path, help="UTF-8 text corpus for prefill prompts")
    ap.add_argument("--include-text", action="store_true", help="also save completions to the local output")
    a = ap.parse_args()
    base = json.loads(Path(a.config).read_text())
    arms = [parse_arm(s) for s in a.arms]
    global LONG
    if a.long_chars:
        LONG = ((f"pp{round(a.long_chars / 3000)}k", a.long_chars),)
    only = set(filter(None, a.only.split(",")))
    prefill = PREFILL + (LONG if a.long else ())
    prefill = [(i, tag, chars) for i, (tag, chars) in enumerate(prefill) if not only or tag in only]
    text = ""
    if prefill:
        if a.text is None:
            ap.error("--text is required for selected prefill requests")
        text = a.text.read_text(encoding="utf-8", errors="ignore")
        min_chars = max(chars for _, _, chars in prefill) + 2
        if len(text) < min_chars:
            ap.error(f"--text must contain at least {min_chars} characters for these requests")
    terminal = a.terminal.resolve()
    if not (terminal / "serve/server.py").is_file():
        ap.error(f"server entry point missing from {terminal}")
    out = open(a.out, "a")
    res: dict = {}
    for rnd in range(a.rounds):
        order = arms if rnd % 2 == 0 else arms[::-1]
        for name, exe, env, xargs, drop, cfgk in order:
            own = dict(cfgk)
            conf = own.pop("__conf__", None)
            cfg = dict(json.loads(Path(conf).read_text()) if conf else base, **own)
            if exe:
                cfg["exe"] = exe
            cfg["args"] = drop_args(list(cfg["args"]), drop) + xargs
            cfg["port"] = a.port
            log = Path(tempfile.gettempdir()) / f"bq4_{name}_r{rnd}.log"
            log.write_text("")
            cfg["log"] = str(log)
            cpath = Path(tempfile.gettempdir()) / f"bq4_{name}.json"
            cpath.write_text(json.dumps(cfg, indent=1))
            penv = dict(os.environ, **env)
            penv.pop("STRATA_API_KEY", None)
            proc = subprocess.Popen([a.python, str(terminal / "serve/server.py"), "--engine", "strata", "--config", str(cpath),
                                     "--host", "127.0.0.1", "--port", str(a.port)], cwd=terminal, env=penv,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                t0 = time.time()
                wait_ready(a.port, proc)
                print(f"round {rnd} {name}: ready in {time.time() - t0:.0f} s", flush=True)
                reqs = [(t, p, a.max_new) for t, p in DECODE]
                for i, tag, chars in prefill:
                    off = (rnd * 7919 + i * 104729) % (len(text) - chars - 1)
                    body = text[off:off + chars]
                    reqs.append((tag, f"[run {rnd}-{i}]\n{body}\n\nIn two sentences, what is the text above about?",
                                 128 if tag in dict(LONG) else 32))
                for tag, prompt, mx in reqs:
                    if only and tag not in only:
                        continue
                    t1 = time.time()
                    r = post(a.port, prompt, mx)
                    wall = time.time() - t1
                    t = r.get("timings", {})
                    row = {"round": rnd, "arm": name, "req": tag, "decode": t.get("predicted_per_second"),
                           "prompt": t.get("prompt_per_second"), "prompt_n": t.get("prompt_n"),
                           "n": r.get("usage", {}).get("completion_tokens"), "wall": round(wall, 2),
                           "text": r["choices"][0]["message"].get("content", "")}
                    public_row = row if a.include_text else {key: value for key, value in row.items() if key != "text"}
                    out.write(json.dumps(public_row, ensure_ascii=False) + "\n")
                    out.flush()
                    res.setdefault(name, {}).setdefault(tag, []).append(row)
                    print(f"  {tag:6s} decode {row['decode'] or 0:7.1f} tok/s  prompt {row['prompt'] or 0:8.1f} tok/s "
                          f"({row['prompt_n']})  n {row['n']}  wall {wall:.1f}s", flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(90)
                except subprocess.TimeoutExpired:
                    proc.kill()
                time.sleep(5)
    print("\nmedians over rounds:")
    tags = [t for t, _ in DECODE] + [t for t, _ in PREFILL + LONG]
    for tag in tags:
        cells = []
        for name, *_ in arms:
            rows = res.get(name, {}).get(tag, [])
            if not rows:
                continue
            d = statistics.median([x["decode"] for x in rows if x["decode"]] or [0])
            p = statistics.median([x["prompt"] for x in rows if x["prompt"]] or [0])
            cells.append(f"{name}: dec {d:6.1f} pp {p:7.1f}")
        if cells:
            print(f"  {tag:6s} | " + " | ".join(cells))
    names = [n for n, *_ in arms]
    if len(names) > 1:
        print("\nidentical greedy text vs", names[0], "(per request, per round):")
        for name in names[1:]:
            same = tot = 0
            for tag in tags:
                for x, y in zip(res.get(names[0], {}).get(tag, []), res.get(name, {}).get(tag, [])):
                    tot += 1
                    same += x["text"] == y["text"]
            print(f"  {name}: {same}/{tot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
