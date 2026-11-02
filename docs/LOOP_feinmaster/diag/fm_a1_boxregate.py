"""Coordinator (2 Nov, local): re-gate A1 exporesid over the box_auto_2 pool (JOB-feinmaster-1 export).
A1 terms R = fm_exporesid - probit(rank(r6_rg blend, W0)) (= G1 cen(ex_cos_old) + G2 cen(ex_cos_B - old), label-free).
(1) residual view: s0 = probit(rank(box blend, box_auto_2.json weights)); column cen(R): fitted g (Gate.one) and fixed g=1.
(2) writes data/fm_a1box_{va,ev}.npy = s0 + R (pool row order / eval.npz order) and data/fm_boxblend_{va,ev}.npy (control)
    for tools/loop/fm_gate.py with POOL=box npz, POOL_W=box json.  Leak: pool scores + val labels only; R is impressions-only."""
import sys, json, os
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, say
from fm_cohorts import load_pool, val_cohorts, cohort_table, within_auc, rk, W0
BOX = os.environ.get("BOXPOOL", os.path.expanduser("~/fm_pool_box2/pool_box_auto_2"))
pr = lambda b: norm.ppf(np.clip(b, 1e-6, 1 - 1e-6))
y, ri, bl6, _ = load_pool()
a1 = np.load(f"{_FMR}/data/fm_exporesid_va.npy"); R = a1 - pr(bl6)
say("R event-mean max |.|", np.abs(R.reshape(-1, 10).mean(1)).max(), "sd", R.std())
z = np.load(BOX + ".npz", allow_pickle=False); Wb = json.load(open(BOX + ".json"))["weights"]
assert (z["va_rowidx"] == ri).all()
blb = rk(sum(w * rk(z[f"va_{k}"]) for k, w in Wb.items())); s0 = pr(blb)
say(f"val AUC r6 blend {AUC(y, bl6):.5f}  A1 {AUC(y, a1):.5f}  box_auto_2 blend {AUC(y, blb):.5f}  box+R(g=1) {AUC(y, s0 + R):.5f}")
say(f"within: r6 {within_auc(bl6, y):.5f} box {within_auc(blb, y):.5f} box+R {within_auc(s0 + R, y):.5f}")
G = Gate(y, s0, len(y) // 10)
fx = np.array([AUC(y[G.fold == f], (s0 + R)[G.fold == f]) - G.base[f] for f in range(4)])
print(f"  {'A1 terms fixed g=1 over box blend':44s} {fx.mean():+.6f} folds {np.round(fx, 5)} ({(fx > 0).sum()}/4 > 0)")
zr = cen(R); G.one(zr, "A1 terms, g fitted (unit-sd column)")
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
d6 = Gate(y, pr(bl6), len(y) // 10); d6.one(zr, "same column over r6 blend (reference)")
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in ("r_ev", "e_user", "e_ts", "h_off", "r_user")}
coh, _ = val_cohorts(T, ri)
for l in cohort_table(y, {"box": blb, "box+A1": s0 + R}, coh): print("  " + l)
np.save(f"{_FMR}/data/fm_a1box_va.npy", s0 + R); np.save(f"{_FMR}/data/fm_boxblend_va.npy", s0)
# eval: R_ev = exporesid_ev - probit(r6 ev blend) in eval.npz order; box ev blend mapped the same way
E = np.load(f"{_FMR}/data/eval.npz", allow_pickle=True)["r_rowid"].astype(str)
pos = {r: i for i, r in enumerate(z["ev_rowid"].tolist())}; idx = np.array([pos[r] for r in E.tolist()])
z6 = np.load(_os.environ.get("POOL6", os.path.expanduser("~/fm_pool/pool_r6_rg.npz")))
assert (z6["ev_rowid"] == z["ev_rowid"]).all()
b6e = rk(sum(W0[k] * rk(z6[f"ev_{k}"]) for k in W0))[idx]; bbe = rk(sum(w * rk(z[f"ev_{k}"]) for k, w in Wb.items()))[idx]
Re = np.load(f"{_FMR}/data/fm_exporesid_ev.npy") - pr(b6e)
say("R_ev event-mean max |.|", np.abs(Re.reshape(-1, 10).mean(1)).max(), "sd", Re.std())
np.save(f"{_FMR}/data/fm_a1box_ev.npy", pr(bbe) + Re); np.save(f"{_FMR}/data/fm_boxblend_ev.npy", pr(bbe))
say("wrote data/fm_a1box_{va,ev}.npy, data/fm_boxblend_{va,ev}.npy")
