# usage: fm_fmtcheck.py new.csv -> exit 0 if header, row count and rowid order match the board-0.830878 file (submission_r6_rg.csv), no NaN, all in [0,1]
import sys, csv, math, os
REF = os.environ.get("REF") or os.path.join(os.environ.get("FM_POOL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "fm_pool"), "submission_r6_rg.csv")
def rd(p):
    with open(p, newline="") as f:
        r = csv.reader(f); h = next(r); rows = list(r)
    return h, [x[0] for x in rows], [x[1] for x in rows]
h0, id0, _ = rd(REF); h1, id1, p1 = rd(sys.argv[1])
bad = [v for v in p1 if not math.isfinite(float(v)) or not (0 <= float(v) <= 1)]
ok = h0 == h1 and sorted(id0) == sorted(id1) and len(set(id1)) == len(id1) and not bad
print(f"{sys.argv[1]}: rows {len(id1)} header {h1} same-order {id0 == id1} -> {'OK' if ok else 'BAD'}"); sys.exit(0 if ok else 1)
