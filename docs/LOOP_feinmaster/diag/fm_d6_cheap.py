"""fm-discoverer round 6, cheap (no refit) checks over A1 + A2 (s0 = data/fm_a1joint14_va.npy), cached joint MAP fits (ts < C4).
 (2) outside option: uncentred MNL log p / P(any) from the joint b14 fit (c = 3.5) as global columns.
 (3) cohort-specific beta / weight: light-cohort columns 1[cohort] * (cen(j_b) - cen(j14)) and 1[cohort] * cen(j14).
 (3b) impression-Rocchio prior direction m_u = mean V14 over the user's slate items in events < C4 (exposure-based taste prior).
Leak-free: U, V fitted on events ts < C4 + history clicks < T0; impressions < C4; labels only for AUCs. Peak < 2 GB.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, _FMR); sys.path.insert(0, _FMR + "/docs/LOOP_feinmaster/diag")
import numpy as np
from fm_d3_common import Gate, cen, load_a1, say, T0, DAY, within_auc
from fm_cohorts import val_cohorts
C4 = T0 + 4 * DAY; NU, NI = 54456, 50000
T = np.load(f"{_FMR}/data/train.npz"); T = {k: T[k] for k in T.files}
y, ri, blend, _ = load_a1()
s0 = np.load(f"{_FMR}/data/fm_a1joint14_va.npy"); assert len(s0) == len(y)
G = Gate(y, s0, len(y) // 10)
tu = T["r_user"][ri].astype(np.int64); ti = T["r_item"][ri].astype(np.int64)
coh, cv = val_cohorts(T, ri)
std = lambda v: (v - v.mean()) / (v.std() + 1e-12)
G.one(cen(np.random.default_rng(1).standard_normal(len(y))), "noise control")
G.one(cen(np.random.default_rng(2).standard_normal(len(y))), "noise control 2")

def load(b):
    U = np.load(f"{_FMR}/data/fm_b2_joint_b{b}_U.npy"); V = np.load(f"{_FMR}/data/fm_b2_joint_b{b}_V.npy"); return U, V
U14, V14 = load(14)
dirs = {}
for b in (4, 6, 9, 14):
    U, V = load(b)
    Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9); Vn = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)
    dirs[b] = (Un[tu] * Vn[ti]).sum(1)
ref = np.load(f"{_FMR}/data/fm_joint_b14_va.npy"); print(f"j14 recompute corr {np.corrcoef(ref, dirs[14])[0, 1]:.6f}", flush=True)

say("(2) outside option / MNL probability, global (uncentred) columns")
z = 14.0 * (U14[tu] * V14[ti]).sum(1).reshape(-1, 10)
for c in (2.5, 3.5, 4.5):
    lse = np.logaddexp(np.log(np.exp(z - z.max(1, keepdims=True)).sum(1)) + z.max(1), c)
    logp = (z - lse[:, None]).ravel(); pany = np.repeat(1 - np.exp(c - lse), 10)
    G.one(std(logp), f"uncentred MNL log p c{c}")
    G.one(std(pany), f"event P(any) c{c} (between only)")
G.one(std(np.repeat(z.max(1), 10)), "event max z (between only)")

say("(3) cohort-specific beta / weight for A2")
light = {"new": coh["new_user"], "empty": coh["empty"], "h1_4": coh["h1_4"], "light(h<=4|new)": coh["h1_4"] | coh["new_user"] | coh["empty"],
         "delay48": coh["delay48"]}
c14 = cen(dirs[14])
for nm, m in light.items():
    G.one(np.where(m, c14, 0.0) / (np.where(m, c14, 0.0).std() + 1e-12), f"extra g on {nm} (n ev {m.sum() // 10})")
    for b in (4, 9):
        d = np.where(m, cen(dirs[b]) - c14, 0.0); G.one(d / (d.std() + 1e-12), f"beta {b} instead of 14 on {nm}")

say("(3b) impression-Rocchio exposure prior in V14 space")
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
Vn = V14 / (np.linalg.norm(V14, axis=1, keepdims=True) + 1e-9)
M = np.zeros((NU, 8)); np.add.at(M, T["e_user"][pe].astype(np.int64), Vn[cand[pe]].sum(1))
mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
col = (mn[tu] * Vn[ti]).sum(1)
print(f"  impression-Rocchio within AUC {within_auc(col, y):.4f}", flush=True)
G.one(cen(col), "cos(impression mean V, v)")
Un14 = U14 / (np.linalg.norm(U14, axis=1, keepdims=True) + 1e-9)
print(f"  mean cos(U14, m_u) over users with both: {np.nanmean(np.where(np.linalg.norm(M,axis=1)>0, (Un14*mn).sum(1), np.nan)):.4f}", flush=True)
