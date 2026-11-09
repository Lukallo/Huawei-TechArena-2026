#!/usr/bin/env python3
"""box1 R164: Fable L1 neighbours (pre-registered two-period, MESSAGES 07:2x). Builds, for SIDE in {va, d6}:
  L1    = fable2_tbgroup's column exactly (KL-NMF G=20 on impressions < cut + target rows, item group x e_tb shrunk log lift, K 300)
  V1/V2 = same with G 10 / 40;  V3 = item-level x tb lift shrunk to the item CTR (K 300);  V4 = user-group (NMF W argmax) x tb lift
  V5    = item-group (G 20) x hour-of-day lift, shrunk to the group x tb rate (K 300)
  SIDE=va python box/box1_r164_l1nb.py  -> box/work/r164/r164_<name>_<side>.npy  (va: pool va_rowidx order, d6: box5_d6_rows order)
"""
import os, numpy as np, scipy.sparse as sp
from sklearn.decomposition import NMF
SIDE = os.environ["SIDE"]; OUT = "box/work/r164"; os.makedirs(OUT, exist_ok=True)
NU, NI, K = 54456, 50000, 300
T = np.load("data/train.npz"); ets, ev, it, us, yy = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"], T["r_click"].astype(float)
rts = ets[ev]; tb = T["e_tb"][ev]; hr = ((rts % 86400) // 3600).astype(np.int64)
if SIDE == "va": CUT = 1737676800; ridx = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
else: CUT = 1737849600; ridx = np.load("box/work/combo13/box5_d6_rows.npy").astype(np.int64); assert (rts[ridx] >= CUT).all()
tu, ti, ttb, thr = us[ridx], it[ridx], tb[ridx], hr[ridx]; pre = rts < CUT
M = sp.csr_matrix((np.ones(pre.sum() + len(ti), np.float32), (np.r_[us[pre], tu], np.r_[it[pre], ti])), shape=(NU, NI))
def lift_col(gi_tr, nG, gi_t, ctx_tr, nC, ctx_t, prior=None):
    key = gi_tr * nC + ctx_tr; c = np.bincount(key, weights=yy[pre], minlength=nG * nC); n = np.bincount(key, minlength=nG * nC)
    if prior is None: pg = np.repeat(np.bincount(gi_tr, weights=yy[pre], minlength=nG) / np.maximum(np.bincount(gi_tr, minlength=nG), 1), nC)
    else: pg = prior
    pg = np.clip(pg, 1e-4, 1)
    lift = np.log((c + K * pg) / (n + K)) - np.log(pg); return lift[gi_t * nC + ctx_t], lift, pg
out = {}
for G, nm in ((20, "L1"), (10, "V1"), (40, "V2")):
    nmf = NMF(G, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=150, random_state=0)
    Wm = nmf.fit_transform(M); H = nmf.components_; g = (H / H.sum(1, keepdims=True)).argmax(0)
    out[nm], lift20, pg20 = lift_col(g[it[pre]], G, g[ti], tb[pre], 4, ttb)
    if G == 20:
        ug = Wm.argmax(1); out["V4"] = lift_col(ug[us[pre]], G, ug[tu], tb[pre], 4, ttb)[0]
        # V5: group x hour, shrunk to the group x tb rate of the hour's bucket (tb = hour // 6 assumed? use empirical map)
        tb_of_hr = np.array([np.bincount(tb[pre][hr[pre] == h], minlength=4).argmax() if (hr[pre] == h).any() else 0 for h in range(24)])
        rate_gtb = np.exp(lift20) * pg20                                       # shrunk group x tb CTR
        prior = rate_gtb.reshape(G, 4)[:, tb_of_hr].ravel()                    # (G x 24) prior
        key = g[it[pre]] * 24 + hr[pre]; c = np.bincount(key, weights=yy[pre], minlength=G * 24); n = np.bincount(key, minlength=G * 24)
        l5 = np.log((c + K * prior) / (n + K)) - np.log(np.clip(prior, 1e-4, 1)); out["V5"] = l5[g[ti] * 24 + thr]
        print(f"[{SIDE}] tb_of_hr {tb_of_hr.tolist()}", flush=True)
ci = np.bincount(it[pre], weights=yy[pre], minlength=NI); ni = np.bincount(it[pre], minlength=NI); g0 = yy[pre].mean()
pi = (ci + 50 * g0) / (ni + 50)
out["V3"] = lift_col(it[pre], NI, ti, tb[pre], 4, ttb, prior=np.repeat(pi, 4))[0]
for k, v in out.items(): np.save(f"{OUT}/r164_{k}_{SIDE}.npy", v.astype(np.float32))
if SIDE == "va":
    ref = np.load("box/work/r164/box4_L1_va.npy").astype(float); print(f"L1 repro vs box4_L1_va: corr {np.corrcoef(out['L1'], ref)[0, 1]:.6f} max|d| {np.abs(out['L1'] - ref).max():.2e}", flush=True)
else:
    ref = np.load("box/work/r164/box4_L1_d6.npy").astype(float); print(f"L1 repro vs box4_L1_d6: corr {np.corrcoef(out['L1'], ref)[0, 1]:.6f} max|d| {np.abs(out['L1'] - ref).max():.2e}", flush=True)
print(f"[{SIDE}] done: " + ", ".join(f"{k} sd {v.std():.4f}" for k, v in out.items()), flush=True)
