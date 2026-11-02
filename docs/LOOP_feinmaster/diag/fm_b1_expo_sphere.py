"""fm-bomb-1 H1 diagnostic: are slates taste-aware in the CLICK sphere, and do exposures carry item-vector evidence?
Everything leak-free: clicks (train labels + history entries) with ts < C4 only; impressions (no labels) with ts < C4; own slate.
"""
import sys, time
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "")); sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
from fm_d3_common import Gate, cen, load_a1, say, T0, DAY, within_auc
ROOT = (_FMR + "")
C = T0 + 4 * DAY
T = np.load(f"{ROOT}/data/train.npz"); T = {k: T[k] for k in T.files}
V = np.load(f"{ROOT}/data/sphfit_c1737676800_k24_lw.npy").astype(np.float64)   # (50000, 8) unit, fitted with cutoff C4
NU, NI = 54456, 50000
y, ri, blend, s0 = load_a1()
r_ts = T["e_ts"][T["r_ev"]]
tu, ti = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64)
say("pool rows", len(ri), "events", len(ri) // 10, "click rate pool", y.mean(), "train", T["r_click"].mean())

# ---- click log before C4: train labelled clicks + history entries (dedup by user,item,ts)
m = (r_ts < C) & (T["r_click"] == 1)
cu, ci, cts = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64), r_ts[m]
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"]))
hm = T["h_ts"] < C
TM = (T0 - 30 * DAY); MUL = np.int64(1 << 20)
tsm = (np.r_[cts, T["h_ts"][hm]] - TM) // 60; assert (tsm >= 0).all() and (tsm < MUL).all()
key = np.unique(np.r_[cu * NI + ci, hu[hm] * NI + T["h_item"][hm]] * MUL + tsm)
ku = key // (NI * MUL); kk = key % (NI * MUL); kit = kk // MUL
say(f"click log < C4: {len(key):,} (train-labelled {m.sum():,}, warm-up < T0 {((kk % MUL) * 60 + TM < T0).sum():,})")
ncl = np.bincount(ku, minlength=NU); Su = np.zeros((NU, 8)); np.add.at(Su, ku, V[kit])
nrm = np.linalg.norm(Su, axis=1, keepdims=True); U = Su / (nrm + 1e-9)   # mean-direction user estimate
icl = np.bincount(kit, minlength=NI)
say("users with >=1 click", (ncl > 0).sum(), "median clicks", np.median(ncl[ncl > 0]), "items clicks median", np.median(icl), "items <5 clicks", (icl < 5).sum())

# ---- (b) are shown items taste-aware?  cos(U_user, V_item) on pool rows vs random items
cos_uv = (U[tu] * V[ti]).sum(1)
rng = np.random.default_rng(0); rnd = (U[tu] * V[rng.integers(0, NI, len(ti))]).sum(1)
has = ncl[tu] > 0
say(f"mean cos(u_hat, v_shown) {cos_uv[has].mean():+.4f} vs random items {rnd[has].mean():+.4f}; clicked rows {cos_uv[has & (y == 1)].mean():+.4f}, non-clicked {cos_uv[has & (y == 0)].mean():+.4f}")
for lo, hi in ((1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 10**6)):
    mm = (ncl[tu] >= lo) & (ncl[tu] < hi)
    print(f"   user clicks [{lo},{hi}): rows {mm.sum():7d} cos shown {cos_uv[mm].mean():+.4f} random {rnd[mm].mean():+.4f} within-AUC(u.v) {within_auc(cos_uv, y, mm):.4f}")

# ---- (c) item vectors from exposures: v~_i = unit( sum over base impressions (< C4, labels unread) of U_user )
mb = r_ts < C
bu, bi = T["r_user"][mb].astype(np.int64), T["r_item"][mb].astype(np.int64)
ok = ncl[bu] > 0
Si = np.zeros((NI, 8)); np.add.at(Si, bi[ok], U[bu[ok]]); nimp = np.bincount(bi[ok], minlength=NI)
Vx = Si / (np.linalg.norm(Si, axis=1, keepdims=True) + 1e-9)
cvv = (Vx * V).sum(1)
say(f"cos(v_expo, v_sphfit) mean {cvv.mean():+.4f}; impressions/item median {np.median(nimp):.0f}")
for lo, hi in ((0, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 100), (100, 10**6)):
    mm = (icl >= lo) & (icl < hi)
    print(f"   item clicks [{lo},{hi}): items {mm.sum():6d} cos(v_expo, v_sph) {cvv[mm].mean():+.4f} median {np.median(cvv[mm]):+.4f} |S_i|/n {np.mean(np.linalg.norm(Si[mm],axis=1)/np.maximum(nimp[mm],1)):.3f}")
# user exposure profile in sphere space (base impressions + own slate), item = sphfit
Pu = np.zeros((NU, 8)); np.add.at(Pu, bu, V[bi]); nb = np.bincount(bu, minlength=NU)
own = V[ti].reshape(-1, 10, 8).sum(1)
Eu = (Pu[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]
Eu_n = Eu / (np.linalg.norm(Eu, axis=1, keepdims=True) + 1e-9)
say(f"cos(user expo profile, u_hat) mean {((Eu_n * U[tu]).sum(1)[has]).mean():+.4f}")

# ---- (d) gates over A1
G = Gate(y, s0, len(y) // 10)
noise = cen(np.random.default_rng(1).standard_normal(len(y)))
G.one(noise, "noise control")
z_uv = cen(cos_uv); G.one(z_uv, "u_hat . v_sphfit (sanity, in blend)")
z_uvx = cen((U[tu] * Vx[ti]).sum(1)); G.one(z_uvx, "u_hat . v_expo")
z_ev = cen((Eu_n * V[ti]).sum(1)); G.one(z_ev, "expo profile(sphere) . v_sphfit")
z_evx = cen((Eu_n * Vx[ti]).sum(1)); G.one(z_evx, "expo profile(sphere) . v_expo")
# shrink: v_mix = unit(a * icl-weighted click vector + expo vector)
for a in (0.5, 2.0):
    Vm = V * (icl[:, None] ** 0.5) * a + Vx * (nimp[:, None] ** 0.5) * 0.3
    Vm /= (np.linalg.norm(Vm, axis=1, keepdims=True) + 1e-9)
    G.one(cen((U[tu] * Vm[ti]).sum(1)), f"u_hat . v_mix(a={a})")
G.multi(np.column_stack([z_uvx, z_ev, z_evx]), "multi [uvx, ev, evx]")
np.save(f"{ROOT}/data/fm_b1_Vx.npy", Vx.astype(np.float32))
