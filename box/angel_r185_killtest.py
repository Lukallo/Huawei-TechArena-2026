#!/usr/bin/env python3
"""angel R185 / Lance L3 kill test (pre-registered 17:12 UTC 4 Nov): does a frequency-aware prior kappa(n) = a + b log(1+n) toward the
user's exposure-profile direction improve the vMF posterior-predictive taste for THIN users? Pre-C4 data only (no val / d6 labels).
Warm users (>= 8 clicked pre-C4 events) truncated to their first n in {1,2,3} clicked events (evidence = those events' clicked items,
beta * sum v; m_hat = unit(sum of all shown V in those events)); posterior natural parameter Mk' = beta * sum v_clicked + kappa(n) m_hat;
score for candidate j = log C_8(|Mk'|) - log C_8(|Mk' + beta v_j|) (the pipeline's per-candidate vMF marginal, pipeline.py:408);
held-out = the same users' clicked events 4+ (< C4): within-event AUC (clicked item vs the 9 others). Vectors: wolfin_joint_b14_c4 V.
Env D (download dir). Kill rule: build Arm A only if best (a, b) beats flat (0, 0) by >= +0.003 within-AUC at EVERY n in {1,2,3}.
"""
import os, numpy as np
from scipy.special import ive
D = os.environ["D"]; BETA = float(os.environ.get("BETA", 14)); d = 8
T = np.load(f"{D}/run/data/train.npz"); V = np.load(f"{D}/box-results/wolfin_joint_b14_c4.npz")["V"].astype(np.float64)
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
e_ts, e_user = T["e_ts"].astype(np.int64), T["e_user"].astype(np.int64); NE = len(e_ts)
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); y = T["r_click"][o].reshape(-1, 10)
clk = y.max(1) > 0; pre = (e_ts < C4) & clk; ev = np.flatnonzero(pre); ev = ev[np.lexsort((e_ts[ev], e_user[ev]))]   # per user, time order
u_ev = e_user[ev]; first = np.r_[0, np.flatnonzero(np.diff(u_ev)) + 1]; cnt = np.diff(np.r_[first, len(ev)])
warm = cnt >= 8; print(f"pre-C4 clicked events {len(ev):,}; users {len(cnt):,}; warm (>= 8) {warm.sum():,}")
def log_cd(k):  # log C_d(kappa) up to a constant, d = 8: (d/2-1) log k - log I_{d/2-1}(k)
    k = np.maximum(k, 1e-9); return (d / 2 - 1) * np.log(k) - (np.log(ive(d / 2 - 1, k)) + k)
rows = []
for n in (1, 2, 3):
    # evidence: first n clicked events; held-out: events 4..end
    E_idx = np.concatenate([ev[f:f + n] for f, c in zip(first[warm], cnt[warm])]); H_idx = np.concatenate([ev[f + 3:f + c] for f, c in zip(first[warm], cnt[warm])])
    uid = np.repeat(np.arange(warm.sum()), n); hu = np.repeat(np.arange(warm.sum()), cnt[warm] - 3)
    ci = cand[E_idx][y[E_idx] == 1]; assert len(ci) == len(E_idx)
    S = np.zeros((warm.sum(), d)); np.add.at(S, uid, V[ci]); Mk = BETA * S
    shown = np.zeros((warm.sum(), d)); np.add.at(shown, np.repeat(uid, 10), V[cand[E_idx]].reshape(-1, d)); mh = shown / (np.linalg.norm(shown, axis=1, keepdims=True) + 1e-9)
    Vh = V[cand[H_idx]]; yh = y[H_idx]
    for a in (0, 2, 5, 10):
        for b in (0, 2, 5):
            kap = a + b * np.log1p(n); M = Mk + kap * mh; km = np.linalg.norm(M, axis=1)
            k2 = np.sqrt(np.maximum(km[hu, None] ** 2 + BETA ** 2 + 2 * BETA * np.einsum("ed,ekd->ek", M[hu], Vh), 1e-12))
            sc = log_cd(km[hu, None]) - log_cd(k2)
            pos = sc[yh == 1][:, None]; neg = sc[yh == 0].reshape(len(H_idx), 9)
            wauc = ((pos > neg).mean(1) + 0.5 * (pos == neg).mean(1)).mean()
            rows.append((n, a, b, wauc)); 
    flat = [r for r in rows if r[0] == n and r[1] == 0 and r[2] == 0][0][3]
    best = max([r for r in rows if r[0] == n], key=lambda r: r[3])
    print(f"n={n}: held-out clicked events {len(H_idx):,}; flat prior within-AUC {flat:.4f}; best (a,b)=({best[1]},{best[2]}) {best[3]:.4f} ({(best[3]-flat)*1e3:+.1f}e-3)")
    print("   grid:", {f"a{a}b{b}": round(w, 4) for (nn, a, b, w) in rows if nn == n})
