#!/usr/bin/env python3
"""The decode part of an nsys run (after the last prompt kernel): busy vs idle GPU time, kernels per window, the short kernels, the spin waits.
    nsys_decode.py RUN.sqlite"""
import sqlite3, sys, collections
c = sqlite3.connect(sys.argv[1])
rows = c.execute("""select k.start, k.end, s.value, k.gridX, k.streamId from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.shortName = s.id
                    order by k.start""").fetchall()
PROMPT = ("cutlass", "native_kernel", "prompt_attn", "gdn_tc_scan", "gr_write_norm", "moe_combine4", "ampere_")
last_prompt = max(e for s, e, n, g, st in rows if n.startswith(PROMPT))
dec = [r for r in rows if r[0] > last_prompt]
span = dec[-1][1] - dec[0][0]
busy, cur_s, cur_e = 0, None, None            # union of kernel intervals over all streams
for s, e, *_ in dec:
    if cur_e is None or s > cur_e:
        if cur_e is not None:
            busy += cur_e - cur_s
        cur_s, cur_e = s, e
    else:
        cur_e = max(cur_e, e)
busy += cur_e - cur_s
heads = [r for r in dec if r[2] == "b6_mmvq_rows_kernel" and r[3] > 100000]   # the target head: one launch a verify window
W = max(1, len(heads))
print(f"decode span {span/1e6:.1f} ms, {W} windows ({span/W/1e6:.2f} ms each incl. the gaps between requests), {len(dec)} kernels ({len(dec)/W:.0f} per window), streams {len({r[4] for r in dec})}")
spin = sum(e - s for s, e, n, *_ in dec if n.startswith("wait_flag") or n.startswith("wait_copy"))
print(f"GPU busy (any stream) {busy/1e6:.1f} ms = {100*busy/span:.1f}%, idle {100*(span-busy)/span:.1f}%; spin-wait kernels {spin/1e6:.1f} ms = {100*spin/span:.1f}% of the span")
hist = collections.Counter()
tot = collections.Counter()
for s, e, n, *_ in dec:
    d = (e - s) / 1e3
    b = "<2us" if d < 2 else "2-5us" if d < 5 else "5-10us" if d < 10 else "10-30us" if d < 30 else ">=30us"
    hist[b] += 1
    tot[b] += e - s
print("kernel durations:", ", ".join(f"{b}: {hist[b]/W:.0f}/window, {tot[b]/1e6/W:.3f} ms/window" for b in ("<2us", "2-5us", "5-10us", "10-30us", ">=30us")))
by = collections.defaultdict(lambda: [0, 0])
for s, e, n, *_ in dec:
    by[n][0] += 1
    by[n][1] += e - s
print("\nper window, by kernel (count, ms, avg us):")
for n, (k, t) in sorted(by.items(), key=lambda x: -x[1][1])[:32]:
    print(f"  {k/W:6.1f}  {t/1e6/W:6.3f} ms  {t/k/1e3:6.1f} us  {n[:70]}")
# gaps on the main stream between consecutive kernels (launch / dependency latency)
main = collections.Counter(r[4] for r in dec).most_common(1)[0][0]
ms = [r for r in dec if r[4] == main]
gaps = [b[0] - a[1] for a, b in zip(ms, ms[1:]) if b[0] > a[1]]
small = sum(g for g in gaps if g < 20000)
print(f"\nmain stream: {len(ms)/W:.0f} kernels/window, gaps under 20 us between them: {small/1e6/W:.3f} ms/window (avg {small/max(1,len([g for g in gaps if g<20000]))/1e3:.2f} us)")
