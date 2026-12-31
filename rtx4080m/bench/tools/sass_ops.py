#!/usr/bin/env python3
"""Which GPU instructions a kernel uses: sass_ops.py BINARY PATTERN... (counts tensor-core / dp4a / fp16 / fp32 opcodes per matching function)"""
import os, re, subprocess, sys, collections
CLASSES = {"HMMA": "tensor core FP16/BF16", "IMMA": "tensor core INT8", "QGMMA": "FP8 MMA", "IDP": "dp4a int8 dot (CUDA cores)",
           "HFMA2": "fp16x2 FMA", "FFMA": "fp32 FMA", "LDGSTS": "cp.async", "LDSM": "ldmatrix", "REDUX": "warp reduce", "SHFL": "warp shuffle"}
binary, pats = sys.argv[1], [re.compile(p) for p in sys.argv[2:]]
out = subprocess.run([os.environ.get("CUOBJDUMP", "cuobjdump"), "-sass", binary], capture_output=True, text=True).stdout
funcs, cur = collections.defaultdict(collections.Counter), None
for line in out.splitlines():
    m = re.match(r"\s*Function : (\S+)", line)
    if m:
        cur = m.group(1) if any(p.search(m.group(1)) for p in pats) else None
        continue
    if cur:
        m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9]*)", line)
        if m:
            funcs[cur][m.group(1)] += 1
dem = subprocess.run(["c++filt"], input="\n".join(funcs), capture_output=True, text=True).stdout.splitlines()
seen = set()
for (name, ops), d in zip(funcs.items(), dem):
    fam = next(p.pattern for p in pats if p.search(name))
    if fam in seen:
        continue
    seen.add(fam)
    found = [f"{k} {ops[k]} ({v})" for k, v in CLASSES.items() if ops.get(k)]
    print(f"{d[:120]}\n    {sum(ops.values())} instr; " + ", ".join(found))
