import sqlite3, collections, sys, bisect
c = sqlite3.connect(sys.argv[1])
rows = c.execute("select k.start, k.end, s.value, k.gridX, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName=s.id order by k.start").fetchall()
heads = [r for r in rows if r[2] == "native_q6_k_mmvq_kernel"]
wins = [(a[0], b[0]) for a, b in zip(heads, heads[1:]) if b[0] - a[0] < 200e6]
W = len(wins); ws = [a for a, b in wins]
def win_of(t):
    i = bisect.bisect_right(ws, t) - 1
    return i if i >= 0 and t < wins[i][1] else -1
dec = [r for r in rows if win_of(r[0]) >= 0 and not r[2].startswith("wait_")]
st = collections.Counter(r[4] for r in dec); main = st.most_common(1)[0][0]
ms = [r for r in dec if r[4] == main]
tot = sum(r[1] - r[0] for r in dec)
print(f"{W} windows; GPU kernel time (all streams, sum) {tot/W/1e6:.2f} ms/window; main stream {sum(r[1]-r[0] for r in ms)/W/1e6:.2f} ms/window, {len(ms)/W:.0f} kernels")
for lim in (2000, 3000, 5000):
    sm = [r for r in ms if r[1] - r[0] < lim]
    print(f"  main-stream kernels < {lim/1000:.0f} us: {len(sm)/W:.0f}/window, {sum(r[1]-r[0] for r in sm)/W/1e6:.3f} ms/window")
