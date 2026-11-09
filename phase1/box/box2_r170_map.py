# box2 R170: map a c3_-cache head output (rows = box/work/k24/c3_Rva = first events in [C3, C7)) onto box3_c3_rows (a75a00e6).
#   python box/box2_r170_map.py <va.npy> <Rva.npy> <out_name>
# Asserts (mia 10:57): rows md5 a75a00e6 and labels == box3_c3_y (69228ea1) on matched rows; every row ts in [C3, C4); 0 event overlap with
# the C4 pool (va_rowidx); rows missing from the cache output only same-user same-second ties of rows the cache has (median-filled).
import hashlib, sys, numpy as np
from sklearn.metrics import roc_auc_score as A
C3, C4 = 1737590400, 1737676800; CI = "/home/dcvetkovic/work/perftest/combo_in"
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
va, R, name = np.load(sys.argv[1]).astype(np.float64), np.load(sys.argv[2]).astype(np.int64), sys.argv[3]
assert len(va) == len(R), (len(va), len(R))
assert md5(f"{CI}/box3_c3_rows.npy").startswith("a75a00e6") and md5(f"{CI}/box3_c3_y.npy").startswith("69228ea1")
rows = np.load(f"{CI}/box3_c3_rows.npy").astype(np.int64); y = np.load(f"{CI}/box3_c3_y.npy").astype(int)
T = np.load("data/train.npz"); ev = T["r_ev"]; ts = T["e_ts"][ev]; usr = T["e_user"][ev] if "e_user" in T.files else T["r_user"]
assert ((ts[rows] >= C3) & (ts[rows] < C4)).all(), "box3 rows outside [C3, C4)"
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"].astype(np.int64)
assert np.intersect1d(ev[rows], ev[vri]).size == 0, "C3 events overlap the C4 pool"
assert (T["r_click"][rows] == y).all(), "box3_c3_y != train.npz labels"
pos = {r: k for k, r in enumerate(R.tolist())}; have = np.array([r in pos for r in rows.tolist()])
miss = rows[~have]; extra = np.setdiff1d(R[(ts[R] >= C3) & (ts[R] < C4)], rows)
key = lambda ix: set(zip(usr[ix].tolist(), ts[ix].tolist()))
assert key(miss) == key(extra), f"{len(miss)} missing rows are not same-second ties"
out = np.full(len(rows), np.nan); out[have] = va[[pos[r] for r in rows[have].tolist()]]
out[~have] = np.median(out[have]); p = f"box/work/r170/{name}_c3_va.npy"
import os; os.makedirs("box/work/r170", exist_ok=True); np.save(p, out)
print(f"{name}_c3_va: {len(out):,} rows in a75a00e6 order, {int((~have).sum())} tie rows median-filled, AUC on box3_c3_y {A(y, out):.5f}, md5 {md5(p)[:8]}")
