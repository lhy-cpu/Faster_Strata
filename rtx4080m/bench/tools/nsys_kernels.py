#!/usr/bin/env python3
"""Per-kernel launch shapes and times from an nsys export (.sqlite): nsys_kernels.py RUN.sqlite [NAME ...]"""
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
names = sys.argv[2:]
where = ("where s.value in (%s)" % ",".join("?" * len(names))) if names else ""
q = f"""select s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory,
        count(*), avg(k.end - k.start), sum(k.end - k.start)
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id {where}
        group by s.value, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY order by sum(k.end - k.start) desc limit 40"""
for r in c.execute(q, names):
    print(f"{r[0][:30]:30s} grid {r[1]:5d}x{r[2]:3d}x{r[3]:2d} block {r[4]:4d}x{r[5]:2d} regs {r[6]:3d} smem {r[7]:6d}  n {r[8]:6d}  avg {r[9]/1e3:7.1f} us  total {r[10]/1e6:7.1f} ms")
