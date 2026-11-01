#!/usr/bin/env python3
"""F1 (loop-feinmaster): history items as exposure evidence for the user exposure profile e_u (r5b_expo.py).

Cutoff C4 = T0 + 4 d, targets = the 479,090 r6_rg pool rows (VAL_DAY=4, one event per user, so every row is in its
user's first target event). Base impressions = train rows with event time < C4 (labels never read).
Extra evidence = the target event's history entries with h_ts < T0 (warm-up clicks; entries in [T0, C4) are already
base impressions: checked 100% present; no pool history entry is >= C4).
  old  = r5b_expo.exposure_feats as in production
  A    = extras added to the profile sum Pb and count nb only (item factors unchanged)
  B    = extras also added to the SVD matrix M (item factors re-fitted)
Reports (i) within-event and cohort AUC of ex_cos / ex1_17 old vs A vs B, (ii) residual gate on the pool:
probit(rank(blend)) init_score + LightGBM (31 leaves, 200 rounds, lr 0.05) on the new-minus-old columns + ex_nimp
(old, new), 4 folds by user, held-out delta vs the plain offset; controls: old columns, noise columns.
Writes data/fm_f1_{A,B}_va.npy (out-of-fold residual scores, pool row order, RVA = data/fm_pool_rva.npy).
"""
import os, time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm
import lightgbm as lgb
from sklearn.metrics import roc_auc_score as AUC
from r5b_expo import exposure_feats, first_event_mask, _unit, BLOCKS, NU, NI
from fm_cohorts import load_pool, val_cohorts, within_auc, cohort_table, T0, DAY

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
F32 = np.float32; C4 = T0 + 4 * DAY; NT = int(os.environ.get("N_THREADS", 4))
_z = np.load("data/train.npz"); T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri)
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < C4                      # leak check: base impressions strictly before C4
base_u, base_i = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
tgt_u, tgt_i, tgt_ts = T["r_user"][ri].astype(np.int64), T["r_item"][ri].astype(np.int64), r_ts[ri]
fm = first_event_mask(tgt_u, tgt_ts); assert fm.all()
ev = T["r_ev"][ri].reshape(-1, 10)[:, 0]; ho = T["h_off"]
hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in ev])
hu = np.repeat(T["e_user"][ev].astype(np.int64), ho[ev + 1] - ho[ev])
assert (T["h_ts"][hidx] < C4).all()
keep = T["h_ts"][hidx] < T0
xu, xi = hu[keep], T["h_item"][hidx][keep].astype(np.int64)
say(f"base rows {len(base_u):,}; extra warm-up history pairs {len(xu):,} for {len(np.unique(xu)):,} users")


def feats_aug(add_to_M, k=24, pw=0.5):
    """exposure_feats with the extra pairs in Pb/nb (and in M if add_to_M). Mirrors r5b_expo.exposure_feats."""
    su = np.r_[base_u, tgt_u[fm]] ; si = np.r_[base_i, tgt_i[fm]]
    if add_to_M:
        su, si = np.r_[su, xu], np.r_[si, xi]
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
    F = {}
    a, b = 1, 17
    F["ex1_17"] = (eu[:, a:b] * fi[:, a:b]).sum(1).astype(F32)
    F["ex_cos"] = ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(F32)
    F["ex_nimp"] = np.log1p(nb[tgt_u]).astype(F32)
    for j in range(1, 17):
        F[f"exd{j}"] = (eu[:, j] * fi[:, j] * np.sqrt(k)).astype(F32)
    return F


COLS = ["ex_cos", "ex1_17"] + [f"exd{j}" for j in range(1, 17)]
Fo = exposure_feats(base_u, base_i, tgt_u, tgt_i, fm); Fo = {c: Fo[c] for c in COLS + ["ex_nimp"]}
say("old features")
FA = feats_aug(False); say("variant A features")
FB = feats_aug(True); say("variant B features")
# sign alignment of SVD factors between old and B (svds sign is arbitrary): flip exd_j if anti-correlated
for j in range(1, 17):
    if np.corrcoef(Fo[f"exd{j}"], FB[f"exd{j}"])[0, 1] < 0:
        FB[f"exd{j}"] = -FB[f"exd{j}"]
print("corr old vs B per factor:", " ".join(f"{np.corrcoef(Fo[f'exd{j}'], FB[f'exd{j}'])[0, 1]:.3f}" for j in range(1, 17)))

# (i) standalone AUCs by cohort
for c in ("ex_cos", "ex1_17"):
    print(f"\n(i) {c}: cohort AUC / within-event AUC, old vs A vs B")
    for line in cohort_table(y, {"old": Fo[c], "A": FA[c], "B": FB[c]}, coh):
        print("   ", line)

# (ii) residual gate
off = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
rng = np.random.default_rng(0); fold = np.repeat(rng.integers(0, 4, E), 10)
P = dict(objective="binary", num_leaves=31, learning_rate=0.05, min_data_in_leaf=200, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=0)


def resid(X, tag):
    oof = np.zeros(n); d = []
    for f in range(4):
        tr, te = fold != f, fold == f
        mdl = lgb.train(P, lgb.Dataset(X[tr], y[tr], init_score=off[tr]), 200)
        oof[te] = off[te] + mdl.predict(X[te], raw_score=True)
        d.append(AUC(y[te], oof[te]) - AUC(y[te], off[te]))
    d = np.array(d)
    print(f"  {tag:34s} held-out {d.mean():+.5f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) | full OOF {AUC(y, oof) - AUC(y, off):+.5f}", flush=True)
    return oof, d


print("\n(ii) residual gate: probit(rank(blend)) + LightGBM, 4 user folds, delta vs plain offset")
noise = rng.normal(size=(n, len(COLS))).astype(F32)
X_A = np.column_stack([FA[c] - Fo[c] for c in COLS] + [Fo["ex_nimp"], FA["ex_nimp"]])
X_B = np.column_stack([FB[c] - Fo[c] for c in COLS] + [Fo["ex_nimp"], FB["ex_nimp"]])
oA, dA = resid(X_A, "A: new-minus-old + nimp")
oB, dB = resid(X_B, "B: new-minus-old + nimp")
resid(np.column_stack([FB[c] for c in COLS] + [FB["ex_nimp"]]), "B: new columns raw + nimp")
resid(np.column_stack([Fo[c] for c in COLS] + [Fo["ex_nimp"]]), "control: old columns + nimp")
resid(np.column_stack([noise, Fo["ex_nimp"][:, None], FA["ex_nimp"][:, None]]), "control: noise + nimp")
for tag, o in (("A", oA), ("B", oB)):
    np.save(f"data/fm_f1_{tag}_va.npy", o.astype(np.float64))
print("\ncohort breakdown, residual OOF vs blend:")
for line in cohort_table(y, {"blend": blend, "resA": oA, "resB": oB}, coh):
    print("   ", line)
say("wrote data/fm_f1_A_va.npy, data/fm_f1_B_va.npy (pool row order; RVA data/fm_pool_rva.npy)")
