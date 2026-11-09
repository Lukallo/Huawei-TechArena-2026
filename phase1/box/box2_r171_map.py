# box2 R171: map a d6_-cache head output (rows = box/work/k24/d6_Rva, VAL_DAY=6 = first events in [C6, C7)) onto box5_d6_rows (dec258b6).
#   python box/box2_r171_map.py <va.npy> <Rva.npy> <out_name>
# Asserts (mia 11:28): rows md5 dec258b6, every row ts in [C6, C7), labels taken from train.npz r_click; rows missing from the cache
# output only same-user same-second ties of rows the cache has (median-filled). No pool-overlap assert: d6 rows include C4-pool events by
# construction; the R170 d6 leg drops them in the gate (Marsellus 11:31).
import hashlib, os, sys, numpy as np
from sklearn.metrics import roc_auc_score as A
C6, C7 = 1737849600, 1737936000; CI = "/home/dcvetkovic/work/perftest/combo_in"
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
va, R, name = np.load(sys.argv[1]).astype(np.float64), np.load(sys.argv[2]).astype(np.int64), sys.argv[3]
assert len(va) == len(R), (len(va), len(R))
assert md5(f"{CI}/box5_d6_rows.npy").startswith("dec258b6")
rows = np.load(f"{CI}/box5_d6_rows.npy").astype(np.int64)
T = np.load("data/train.npz"); ev = T["r_ev"]; ts = T["e_ts"][ev]; usr = T["e_user"][ev]; y = T["r_click"][rows].astype(int)
assert ((ts[rows] >= C6) & (ts[rows] < C7)).all(), "d6 rows outside [C6, C7)"
pos = {r: k for k, r in enumerate(R.tolist())}; have = np.array([r in pos for r in rows.tolist()])
miss = rows[~have]; extra = np.setdiff1d(R[(ts[R] >= C6) & (ts[R] < C7)], rows)
key = lambda ix: set(zip(usr[ix].tolist(), ts[ix].tolist()))
assert key(miss) == key(extra), f"{len(miss)} missing rows are not same-second ties"
out = np.full(len(rows), np.nan); out[have] = va[[pos[r] for r in rows[have].tolist()]]
out[~have] = np.median(out[have]); os.makedirs("box/work/r171", exist_ok=True); p = f"box/work/r171/{name}_c6_va.npy"; np.save(p, out)
print(f"{name}_c6_va: {len(out):,} rows in dec258b6 order, {int((~have).sum())} tie rows median-filled, AUC on d6 labels {A(y, out):.5f}, md5 {md5(p)[:8]}")
