#!/usr/bin/env python3
"""One long conversation (turn 1 reads ~CHARS of text), a follow-up, an unrelated short request, another follow-up:
the prompt tokens each one reused, its time, and the RAM split after each step (MemAvailable, the engine's anonymous memory,
the experts file in the page cache)."""
import argparse, ctypes, json, mmap, os, subprocess, time, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--key-file", type=Path)
ap.add_argument("--text", type=Path, required=True)
ap.add_argument("--experts", type=Path, required=True, help="experts.bin for the running model")
ap.add_argument("--chars", type=int, default=300_000)
ap.add_argument("--pid", type=int, help="PID of the running engine")
a = ap.parse_args()
key = a.key_file.read_text().strip() if a.key_file else ""

def post(messages, max_tokens=48):
    body = {"messages": messages, "max_tokens": max_tokens, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(f"{a.url}/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    t = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    return d, time.time() - t

def cached_gib(path):
    libc = ctypes.CDLL("libc.so.6"); libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]; libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    size = os.path.getsize(path); fd = os.open(path, os.O_RDONLY)
    a = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0); n = (size + 4095) // 4096
    v = ctypes.create_string_buffer(n); libc.mincore(ctypes.c_void_p(a), size, v)
    libc.munmap(ctypes.c_void_p(a), size); os.close(fd)
    return sum(b & 1 for b in v.raw) * 4096 / 2**30

def ram(tag):
    mi = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    pid = [a.pid] if a.pid else subprocess.run(["pgrep", "-f", "strata-gyro --serve"], capture_output=True, text=True).stdout.split()
    anon = swap = 0
    if pid:
        for l in open(f"/proc/{pid[0]}/smaps_rollup"):
            if l.startswith("Anonymous:"): anon = int(l.split()[1])
            if l.startswith("Swap:"): swap = int(l.split()[1])
    print(f"  [{tag}] MemAvailable {mi['MemAvailable']/2**20:5.2f} GiB | engine anon {anon/2**20:5.2f} GiB, swapped {swap/2**20:4.2f} GiB | "
          f"experts in page cache {cached_gib(a.experts):5.2f} / {a.experts.stat().st_size / 2**30:.2f} GiB | swap used {(mi['SwapTotal']-mi['SwapFree'])/2**20:4.2f} GiB", flush=True)

def show(tag, d, wall):
    t = d.get("timings", {})
    print(f"{tag:10s} prompt {t.get('prompt_n', 0) + t.get('cache_n', 0):7d} tokens, reused {t.get('cache_n', 0):7d}, read {t.get('prompt_n', 0):7d} "
          f"at {t.get('prompt_per_second', 0):7.1f} tok/s, decode {t.get('predicted_per_second', 0):5.1f} tok/s, wall {wall:6.1f} s", flush=True)

text = a.text.read_text(encoding="utf-8", errors="ignore")[:a.chars]
ram("start")
conv = [{"role": "user", "content": f"{text}\n\nIn two sentences, what is the text above about?"}]
d, w = post(conv); show("turn 1", d, w); ram("after turn 1")
conv += [d["choices"][0]["message"], {"role": "user", "content": "Name three specific details from it."}]
d, w = post(conv); show("turn 2", d, w); ram("after turn 2")
conv += [d["choices"][0]["message"], {"role": "user", "content": "Which detail is the most surprising, and why?"}]
d, w = post([{"role": "user", "content": "Give a five-word title for a chat about refrigerators."}], 16); show("other req", d, w); ram("after other")
d, w = post(conv); show("turn 3", d, w); ram("after turn 3")
