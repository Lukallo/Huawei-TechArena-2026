# usage: fmtcheck.py new.csv  -> exit 0 if header, row count and rowid order match the board-0.830878 r6_rg file, no NaN
import sys, csv, math
def rd(p):
    with open(p, newline="") as f:
        r = csv.reader(f); h = next(r); rows = list(r)
    return h, [x[0] for x in rows], [x[1] for x in rows]
h0, id0, _ = rd("data/pool/submission_r6_rg.csv"); h1, id1, p1 = rd(sys.argv[1])
bad = [float(v) for v in p1 if not (0 <= float(v) <= 1) or math.isnan(float(v))]
ok = h0 == h1 and id0 == id1 and not bad
print(f"{sys.argv[1]}: rows {len(id1)} header {h1} -> {'OK' if ok else 'BAD'}"); sys.exit(0 if ok else 1)
