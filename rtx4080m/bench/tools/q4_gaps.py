import sqlite3, collections, sys, bisect
c = sqlite3.connect(sys.argv[1])
rows = c.execute("select k.start, k.end, s.value, k.gridX, k.blockX, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start").fetchall()
heads = [r for r in rows if r[2] == "b6_mmvq_rows_kernel" and r[3] > 100000]
wins = [(a[0], b[0]) for a, b in zip(heads, heads[1:]) if b[0] - a[0] < 100e6]
W = len(wins); main = 23
win_starts = [a for a, b in wins]
def win_of(t):
    i = bisect.bisect_right(win_starts, t) - 1
    return i if i >= 0 and t < wins[i][1] else -1
dec = [r for r in rows if win_of(r[0]) >= 0]
per = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
for s, e, n, g, b, st in dec:
    per[st][n][0] += 1; per[st][n][1] += e - s
for st, d in sorted(per.items(), key=lambda x: -sum(v[1] for v in x[1].values()))[:6]:
    print(f"stream {st}: busy {sum(v[1] for v in d.values())/W/1e6:.2f} ms/window")
    for n, (k, t) in sorted(d.items(), key=lambda x: -x[1][1])[:7]:
        print(f"    {k/W:6.1f}/w {t/W/1e6:6.3f} ms/w  {n[:60]}")
ms = [r for r in dec if r[5] == main]
gaps = [(p[1], q[0], q[2]) for p, q in zip(ms, ms[1:]) if q[0] - p[1] > 5000 and win_of(p[1]) == win_of(q[0]) >= 0]
gstarts = [g[0] for g in gaps]
res = collections.defaultdict(lambda: collections.defaultdict(int)); tot = collections.Counter(); cnt = collections.Counter()
for g0, g1, name in gaps:
    tot[name] += g1 - g0; cnt[name] += 1
for s, e, n, g, b, st in dec:
    if st == main:
        continue
    i = max(0, bisect.bisect_right(gstarts, s) - 1)
    while i < len(gaps) and gaps[i][0] < e:
        g0, g1, name = gaps[i]
        if g1 > s:
            res[name][(st, n)] += min(e, g1) - max(s, g0)
        i += 1
for name, t in tot.most_common(8):
    print(f"\ngaps >5us before {name}: {cnt[name]/W:.1f}/window, {t/W/1e6:.2f} ms/window; other streams inside them (ms/window):")
    for (st, n), u in sorted(res[name].items(), key=lambda x: -x[1])[:6]:
        print(f"    stream {st:3d} {u/W/1e6:6.3f}  {n[:60]}")
