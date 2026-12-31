import sqlite3, collections, sys, bisect
c = sqlite3.connect(sys.argv[1])
rows = c.execute("select k.start, k.end, s.value, k.gridX, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start").fetchall()
heads = [r for r in rows if r[2] == "b6_mmvq_rows_kernel" and r[3] > 100000]
wins = [(a[0], b[0]) for a, b in zip(heads, heads[1:]) if b[0] - a[0] < 100e6]
W = len(wins); ws = [a for a, b in wins]
def win_of(t):
    i = bisect.bisect_right(ws, t) - 1
    return i if i >= 0 and t < wins[i][1] else -1
ms = [r for r in rows if r[4] == 23 and win_of(r[0]) >= 0]
span = sum(b - a for a, b in wins)
for lim in (2000, 3000, 5000):
    sm = [r for r in ms if r[1] - r[0] < lim and not r[2].startswith("wait_")]
    print(f"main-stream kernels < {lim/1000:.0f} us: {len(sm)/W:6.1f}/window, {sum(r[1]-r[0] for r in sm)/W/1e6:.3f} ms/window = {100*sum(r[1]-r[0] for r in sm)/span:.1f}% of the window")
g = [q[0] - p[1] for p, q in zip(ms, ms[1:]) if 0 <= q[0] - p[1] < 2000 and win_of(p[1]) == win_of(q[0])]
print(f"launch gaps between back-to-back main-stream kernels (< 2 us): {len(g)/W:.0f}/window, {sum(g)/W/1e6:.3f} ms/window, median {sorted(g)[len(g)//2]/1e3:.2f} us")
