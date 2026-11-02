#!/usr/bin/env python3
"""A1 expo_resid (loop-feinmaster builder): fixed-coefficient within-event exposure residual over the r6_rg blend.

  s = probit(rank(pool blend, fixed W0)) + G1 * cen(ex_cos_old) + G2 * cen(ex_cos_B - ex_cos_old)
cen = centred within event (10 rows), divided by its sd over all target rows. G1 = 0.03, G2 = 0.02 (F1 cross-fit, no refit).
ex_cos_old = r5b_expo.exposure_feats (base impressions < cutoff + own slate); ex_cos_B = same with extra (user, item) pairs =
target-event history entries with h_ts < T0 added to the SVD matrix and to the profile sum/count (fm_f1_histexpo.feats_aug(True)).

  python3 fm_a1_exporesid.py va   -> data/fm_exporesid_va.npy (pool va_rowidx order; RVA data/fm_pool_rva.npy), cutoff C4
  python3 fm_a1_exporesid.py ev   -> data/fm_exporesid_ev.npy (eval.npz row order), cutoff C7, base = all train rows
                                     also data/fm_exporesid_evblend.npy (the probit blend term, eval.npz order) for checks
Labels are never read for features (only y_va for the printed val AUCs).
"""
import sys, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
from r5b_expo import exposure_feats, first_event_mask, _unit, NU, NI
from fm_cohorts import load_pool, POOL, W0, rk, T0, DAY

G1, G2 = 0.03, 0.02
F32 = np.float32
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
MODE = sys.argv[1]; assert MODE in ("va", "ev")


def ex_cos_aug(base_u, base_i, tgt_u, tgt_i, fm, xu, xi, k=24, pw=0.5):
    """variant B of fm_f1_histexpo.feats_aug(add_to_M=True), ex_cos only."""
    su = np.r_[base_u, tgt_u[fm], xu]; si = np.r_[base_i, tgt_i[fm], xi]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=k, random_state=0)
    o = np.argsort(-s); Fi = _unit(Vt[o].T * np.sqrt(s[o])).astype(F32)
    del M, Mn
    bu, bi = np.r_[base_u, xu], np.r_[base_i, xi]
    nb = np.bincount(bu, minlength=NU).astype(F32)
    Pb = np.zeros((NU, k), F32); np.add.at(Pb, bu, Fi[bi])
    fi = Fi[tgt_i]; own = fi.reshape(-1, 10, k).sum(1)
    eu = (Pb[tgt_u] + np.repeat(own, 10, 0)) / (nb[tgt_u] + 10)[:, None]
    return ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(F32)


def cen(v):
    w = (v.reshape(-1, 10) - v.reshape(-1, 10).mean(1, keepdims=True)).ravel().astype(np.float64)
    return w / (w.std() + 1e-12)


Tz = np.load("data/train.npz")
T = {k: Tz[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
r_ts = T["e_ts"][T["r_ev"]]
if MODE == "va":
    C = T0 + 4 * DAY
    y, ri, blend, _ = load_pool()
    m = r_ts < C
    base_u, base_i = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
    S = T; ev = T["r_ev"][ri].reshape(-1, 10)[:, 0]
    tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
    assert (T["r_ev"][ri].reshape(-1, 10) == ev[:, None]).all()
else:
    C = T0 + 7 * DAY
    assert (r_ts < C).all(), "train rows not all < C7"
    base_u, base_i = T["r_user"].astype(np.int64), T["r_item"].astype(np.int64)
    Ez = np.load("data/eval.npz", allow_pickle=True)
    S = {k: Ez[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
    rev = S["r_ev"].reshape(-1, 10); assert (rev == rev[:, :1]).all(); ev = rev[:, 0]
    assert len(np.unique(ev)) == len(ev) == 52939
    assert (S["e_ts"] >= C).all(), "eval event before C7"
    tgt_u, tgt_i, tgt_ts = S["r_user"].astype(np.int64), S["r_item"].astype(np.int64), S["e_ts"][S["r_ev"]]
    assert (S["e_user"][ev] == tgt_u[::10]).all()
fm = first_event_mask(tgt_u, tgt_ts); say(f"{MODE}: targets {len(tgt_u):,}, first-event rows {fm.mean():.3f}")
assert fm.all()

# history extras: entries with h_ts < T0 (entries in [T0, C) must already be base impressions)
ho = S["h_off"]; hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in ev])
hu = np.repeat(S["e_user"][ev].astype(np.int64), ho[ev + 1] - ho[ev]); hts = S["h_ts"][hidx]; hit = S["h_item"][hidx].astype(np.int64)
say(f"history entries {len(hidx):,}: < T0 {(hts < T0).sum():,}; [T0, C) {((hts >= T0) & (hts < C)).sum():,}; >= C {(hts >= C).sum():,}")
assert (hts < C).all(), "history entry at/after the cutoff"
mid = (hts >= T0) & (hts < C)
if mid.any():
    bkey = np.unique(base_u * NI + base_i)
    inb = np.isin(hu[mid] * NI + hit[mid], bkey)
    say(f"CHECK [T0, C) history entries already base impressions: {inb.sum():,}/{mid.sum():,} = {inb.mean():.4%}")
    assert inb.all(), "dedup needed"
    del bkey
keep = hts < T0; xu, xi = hu[keep], hit[keep]
say(f"extra pairs {len(xu):,} for {len(np.unique(xu)):,} users")

old = exposure_feats(base_u, base_i, tgt_u, tgt_i, fm)["ex_cos"]; say("old ex_cos")
newB = ex_cos_aug(base_u, base_i, tgt_u, tgt_i, fm, xu, xi); say("B ex_cos")
resid = G1 * cen(old) + G2 * cen(newB - old)

if MODE == "va":
    off = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)); s = off + resid
    print(f"val AUC blend {AUC(y, blend):.5f} -> exporesid {AUC(y, s):.5f} ({AUC(y, s) - AUC(y, blend):+.5f}, in-sample g)")
    ref = np.load("data/fm_f1_joint_va.npy")
    print(f"corr vs fm_f1_joint_va (OOF) {np.corrcoef(s, ref)[0, 1]:.6f}, max abs diff {np.abs(s - ref).max():.4f}")
    np.save("data/fm_exporesid_va.npy", s); say("wrote data/fm_exporesid_va.npy (RVA data/fm_pool_rva.npy)")
else:
    z = np.load(POOL)
    bl = rk(sum(W0[k] * rk(z[f"ev_{k}"]) for k in W0))            # pool ev_rowid order
    pos = {r: i for i, r in enumerate(z["ev_rowid"].tolist())}
    idx = np.array([pos[r] for r in Ez["r_rowid"].tolist()])          # eval.npz order <- pool order
    bl = bl[idx]
    off = norm.ppf(np.clip(bl, 1e-6, 1 - 1e-6)); s = off + resid
    print(f"eval: resid sd {resid.std():.4f}, off sd {off.std():.4f}, corr(s, off) {np.corrcoef(s, off)[0, 1]:.6f}")
    np.save("data/fm_exporesid_evblend.npy", off); np.save("data/fm_exporesid_ev.npy", s)
    say("wrote data/fm_exporesid_ev.npy, data/fm_exporesid_evblend.npy (eval.npz order)")
