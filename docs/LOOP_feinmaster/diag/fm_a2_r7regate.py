"""Coordinator: re-gate A2 over the box_r7joint_refit pool (JOB-feinmaster-2 export). BOXPOOL=<path without .npz/.json>.
S = probit(rank(refit blend, json weights)); R = A1 terms, J = cen(joint b14) from ~/fm_a2box (pool row order, see a2-parts zip).
Residual view (fm_d3_common.Gate): R+0.105J fixed over S, J fitted over S+R (cross-fit), noise; cohorts. Writes data/fm_a2r7_{va,ev}.npy
(S+R+0.105J), data/fm_a1r7_{va,ev}.npy (S+R), data/fm_r7blend_{va,ev}.npy (S control), data/fm_j14cen_{va,ev}.npy; va pool order, ev ev_rowid order
remapped to eval.npz order for fm_gate.  Leak: R, J label-free; val labels only in gates."""
import sys, json, os
_FMR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, say
from fm_cohorts import val_cohorts, cohort_table, within_auc, rk
BOX = os.environ["BOXPOOL"]; P = os.path.expanduser("~/fm_a2box")
pr = lambda b: norm.ppf(np.clip(b, 1e-6, 1 - 1e-6))
z = np.load(BOX + ".npz", allow_pickle=False); W = json.load(open(BOX + ".json"))["weights"]
y = z["y_va"].astype(np.int8); ri = z["va_rowidx"]
assert (ri == np.load(f"{P}/va_rowidx.npy")).all() and (z["ev_rowid"] == np.load(f"{P}/ev_rowid.npy")).all()
R, J = np.load(f"{P}/a1terms_va.npy"), np.load(f"{P}/j14cen_va.npy"); Re, Je = np.load(f"{P}/a1terms_ev.npy"), np.load(f"{P}/j14cen_ev.npy")
bl = rk(sum(w * rk(z[f"va_{k}"]) for k, w in W.items())); S = pr(bl)
ble = rk(sum(w * rk(z[f"ev_{k}"]) for k, w in W.items())); Se = pr(ble)
say(f"weights {W}"); say(f"val AUC refit blend {AUC(y, bl):.5f}  +R {AUC(y, S + R):.5f}  +R+0.105J {AUC(y, S + R + 0.105 * J):.5f}")
say(f"within: blend {within_auc(bl, y):.5f}  +R+0.105J {within_auc(S + R + 0.105 * J, y):.5f}")
G = Gate(y, S, len(y) // 10)
for tag, add in (("A1 terms fixed over refit", R), ("A2 fixed (R + 0.105 J) over refit", R + 0.105 * J)):
    d = np.array([AUC(y[G.fold == f], (S + add)[G.fold == f]) - G.base[f] for f in range(4)])
    print(f"  {tag:44s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0)", flush=True)
G2 = Gate(y, S + R, len(y) // 10); G2.one(J, "J g cross-fit over refit + R (honest)"); G2.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in ("r_ev", "e_user", "e_ts", "h_off", "r_user")}
coh, _ = val_cohorts(T, ri)
for l in cohort_table(y, {"refit": bl, "refit+A2": S + R + 0.105 * J}, coh): print("  " + l)
E = np.load(f"{_FMR}/data/eval.npz", allow_pickle=True)["r_rowid"].astype(str); pos = {r: i for i, r in enumerate(z["ev_rowid"].astype(str).tolist())}
ix = np.array([pos[r] for r in E.tolist()])  # eval.npz order <- pool order
for n, v, e in (("a2r7", S + R + 0.105 * J, Se + Re + 0.105 * Je), ("a1r7", S + R, Se + Re), ("r7blend", S, Se), ("j14cen", J, Je)):
    np.save(f"{_FMR}/data/fm_{n}_va.npy", v); np.save(f"{_FMR}/data/fm_{n}_ev.npy", e[ix])
say("wrote data/fm_{a2r7,a1r7,r7blend,j14cen}_{va,ev}.npy (ev in eval.npz order)")
