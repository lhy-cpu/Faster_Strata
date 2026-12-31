#!/usr/bin/env python3
"""Speed and GPU power of the server already running (no restart): live_bench.py [--url http://127.0.0.1:8080] [--key-file F] [--rounds 2]

Warm-up (~5 s of decode, the laptop GPU's boost), then per round: two decode requests (code, Chinese; 256 tokens) and fresh 16K / 32K
prompts.  nvidia-smi is sampled every 0.5 s during each request: mean / peak power draw and mean SM clock."""
import argparse, json, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_q4 import DECODE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--key-file", type=Path)
ap.add_argument("--text", required=True, type=Path)
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--tag", default="")
a = ap.parse_args()
key = a.key_file.read_text().strip() if a.key_file else ""
text = a.text.read_text(encoding="utf-8", errors="ignore")
if len(text) < 96_002:
    ap.error("--text must contain at least 96002 characters")

def post(content, n):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(a.url + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())

def sampled(fn):
    samples, stop = [], threading.Event()
    def run():
        while not stop.is_set():
            out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,temperature.gpu", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout.split(",")
            try:
                samples.append(tuple(float(x) for x in out))
            except ValueError:
                pass
            time.sleep(0.5)
    t = threading.Thread(target=run); t.start()
    try:
        r = fn()
    finally:
        stop.set(); t.join()
    return r, samples

post("Write the numbers from one to two hundred in English words, separated by commas.", 700)
res = {}
for rnd in range(a.rounds):
    reqs = [(t, p, 256) for t, p in DECODE if t in ("code", "zh")]
    for i, (tag, chars) in enumerate((("pp16k", 48_000), ("pp32k", 96_000))):
        off = (int(time.time()) * 7919 + rnd * 104729 + i * 15485863) % (len(text) - chars - 1)
        reqs.append((tag, f"[live {time.time()}]\n{text[off:off + chars]}\n\nIn two sentences, what is the text above about?", 32))
    for tag, prompt, n in reqs:
        r, s = sampled(lambda: post(prompt, n))
        t = r.get("timings", {})
        pw = [x[0] for x in s if x[0] < 400]          # (the laptop reports a bogus 588 W now and then at idle)
        row = (t.get("predicted_per_second") or 0, t.get("prompt_per_second") or 0, statistics.mean(pw) if pw else 0, max(pw) if pw else 0,
               statistics.mean(x[1] for x in s) if s else 0, max(x[2] for x in s) if s else 0)
        res.setdefault(tag, []).append(row)
        print(f"{a.tag} r{rnd} {tag:6s} decode {row[0]:6.1f}  prompt {row[1]:7.1f} tok/s | power mean {row[2]:5.1f} W peak {row[3]:5.1f} W | SM {row[4]:5.0f} MHz | {row[5]:.0f} C", flush=True)
print(f"\n{a.tag} medians:")
for tag, rows in res.items():
    m = [statistics.median(c) for c in zip(*rows)]
    print(f"  {tag:6s} decode {m[0]:6.1f}  prompt {m[1]:7.1f} tok/s | power mean {m[2]:5.1f} W peak {m[3]:5.1f} W | SM {m[4]:5.0f} MHz | max {m[5]:.0f} C")
