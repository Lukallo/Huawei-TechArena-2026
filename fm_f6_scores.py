#!/usr/bin/env python3
"""F6 (loop-feinmaster, fm-executor): time robustness of A1 / A2. Scores for one split, built with the same code at both cutoffs.

  python3 fm_f6_scores.py D      D = 1 (FAR split, C1 = T0 + 1 d, delays to 144 h) or 4 (STANDARD split, C4)

Targets = each user's FIRST train event with e_ts >= C (train labels; same selection as the pool's VAL_DAY=4 rows).
At C4 the target set is checked against the pool's va_rowidx and, if equal, put in pool row order (same gate folds).
Scores per target row (label-free):
  base  = probit(rank(u.v)), v = lsphfit sphere vectors fitted at C (data/sphfit_c{C}_k24_lw.npy), u = mean of v over the user's
          clicks before C (train rows r_click = 1, ts < C) plus warm-up history clicks h_ts < T0 (dedup by user, item, minute)
  old   = r5b_expo.exposure_feats ex_cos (base impressions ts < C + own slate)
  B     = history-augmented ex_cos (fm_f1_histexpo.feats_aug(add_to_M=True)): extras = target-event history entries h_ts < T0
  j14   = joint MAP (fm_b2_joint.py logic) beta 14, OUTER 2, from the sphfit-at-C start, fit on events ts < C + warm-up clicks
          h_ts < T0; score cos(U_u, V_i). At C4 compared with data/fm_joint_b14_va.npy.
Writes data/fm_f6_c{D}.npz (rows, y, ev, base, old, B, j14, uimp, hl, dh). Labels y saved only for the gate script's AUCs.
"""
import sys, os, time
R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R)
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm, rankdata
import torch
from sklearn.metrics import roc_auc_score as AUC
from r5b_expo import exposure_feats, first_event_mask, _unit, NU, NI
from fm_cohorts import cohort_vars, within_auc, T0, DAY, POOL

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
F32 = np.float32
D = int(sys.argv[1]); C = T0 + D * DAY
torch.set_num_threads(int(os.environ.get("N_THREADS", 8)))
_z = np.load(f"{R}/data/train.npz"); T = {k: _z[k] for k in _z.files}
r_ts = T["e_ts"][T["r_ev"]]; ets = T["e_ts"]

# ---------------- targets: first train event per user at or after C
order = np.lexsort((ets, T["e_user"])); po = order[ets[order] >= C]; pu = T["e_user"][po]
tgt = po[np.r_[True, pu[1:] != pu[:-1]]]
# ties: a user's first post-cutoff event can share its timestamp with a second event; the lower event index is kept (the pool does
# the same for the tied users it keeps, but drops 19 of 31 tied users at C4 by a rule we could not identify; reported, not mirrored)
pts = ets[po]; tie = np.r_[(pu[1:] == pu[:-1]) & (pts[1:] == pts[:-1]), False]
print(f"C{D}: {int(tie[np.r_[True, pu[1:] != pu[:-1]]].sum())} users have their first post-cutoff event tied in time with a second event")
blk = np.full(len(ets), -1, np.int64); blk[T["r_ev"][::10]] = np.arange(len(T["r_ev"]) // 10)
assert (T["r_ev"].reshape(-1, 10) == T["r_ev"][::10][:, None]).all()
if D == 4:
    z = np.load(POOL); ri = z["va_rowidx"]; pev = T["r_ev"][ri].reshape(-1, 10)[:, 0]
    a, b = set(tgt.tolist()), set(pev.tolist())
    print(f"C4 CHECK target events {len(a):,} vs pool events {len(b):,}: common {len(a & b):,}, only mine {len(a - b):,}, only pool {len(b - a):,}")
    myrows = np.sort((blk[tgt][:, None] * 10 + np.arange(10)).ravel())
    print(f"C4 CHECK row sets equal: {np.array_equal(myrows, np.sort(ri))}")
    if b <= a:
        print(f"C4: restricting to the pool's {len(b):,} events (dropping {len(a - b)} of mine) in pool row order")
        tgt = pev                                                         # pool event order -> same gate folds as fm_gate / Gate
        rows = ri.astype(np.int64)
        assert (z["y_va"].astype(np.int8) == T["r_click"][rows]).all()
        print("C4: using pool row order (va_rowidx); y_va == train r_click on those rows")
    else:
        tgt = np.sort(tgt); rows = (blk[tgt][:, None] * 10 + np.arange(10)).ravel()
else:
    tgt = np.sort(tgt); rows = (blk[tgt][:, None] * 10 + np.arange(10)).ravel()
assert (T["r_ev"][rows].reshape(-1, 10) == tgt[:, None]).all() and (ets[tgt] >= C).all()
E = len(tgt); y = T["r_click"][rows].astype(np.int8)
tu, ti = T["r_user"][rows].astype(np.int64), T["r_item"][rows].astype(np.int64)
assert (T["e_user"][tgt] == tu[::10]).all()
uimp, hl, dh = cohort_vars(T["e_user"], ets, T["h_off"], T["r_ev"][rows], C, T["r_user"], r_ts)
say(f"C{D}: target events {E:,}, rows {len(rows):,}, delays {dh.min():.2f}-{dh.max():.2f} h, has-click {np.mean(y.reshape(-1, 10).sum(1) > 0):.4f}")

# ---------------- base impressions and history extras
m = r_ts < C
base_u, base_i = T["r_user"][m].astype(np.int64), T["r_item"][m].astype(np.int64)
ho = T["h_off"]; hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in tgt])
hu = np.repeat(T["e_user"][tgt].astype(np.int64), ho[tgt + 1] - ho[tgt]); hts = T["h_ts"][hidx]; hit = T["h_item"][hidx].astype(np.int64)
print(f"target history entries {len(hidx):,}: < T0 {(hts < T0).sum():,}; [T0, C) {((hts >= T0) & (hts < C)).sum():,}; >= C {(hts >= C).sum():,} (must be 0)")
assert (hts < C).all(), "history entry at/after the cutoff"
mid = (hts >= T0) & (hts < C)
if mid.any():
    inb = np.isin(hu[mid] * NI + hit[mid], np.unique(base_u * NI + base_i))
    print(f"CHECK [T0, C) target history entries already base impressions: {inb.sum():,}/{mid.sum():,} = {inb.mean():.4%}")
keep = hts < T0; xu, xi = hu[keep], hit[keep]
fm = first_event_mask(tu, ets[T["r_ev"][rows]]); assert fm.all()


def ex_cos_aug(k=24, pw=0.5):
    """variant B of fm_f1_histexpo.feats_aug(add_to_M=True), ex_cos only (= fm_a1_exporesid.ex_cos_aug)."""
    su = np.r_[base_u, tu[fm], xu]; si = np.r_[base_i, ti[fm], xi]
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
    fi = Fi[ti]; own = fi.reshape(-1, 10, k).sum(1)
    eu = (Pb[tu] + np.repeat(own, 10, 0)) / (nb[tu] + 10)[:, None]
    return ((eu[:, 1:] * fi[:, 1:]).sum(1) / (np.linalg.norm(eu[:, 1:], axis=1) + 1e-9)).astype(F32)


old = exposure_feats(base_u, base_i, tu, ti, fm)["ex_cos"]; say("old ex_cos")
newB = ex_cos_aug(); say("B ex_cos")
if D == 4 and os.path.exists(f"{R}/data/fm_exporesid_va.npy") and np.array_equal(rows, np.load(f"{R}/data/fm_pool_rva.npy")):
    from fm_cohorts import load_pool
    _, _, blend, _ = load_pool()
    cen_ = lambda v: (lambda w: w / (w.std() + 1e-12))((v.reshape(-1, 10) - v.reshape(-1, 10).mean(1, keepdims=True)).ravel().astype(np.float64))
    a1 = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6)) + 0.03 * cen_(old) + 0.02 * cen_(newB - old)
    ref = np.load(f"{R}/data/fm_exporesid_va.npy")
    print(f"C4 CHECK A1 terms reproduce data/fm_exporesid_va.npy: max abs diff {np.abs(a1 - ref).max():.2e}")
del base_u, base_i

# ---------------- sphere vectors at C, warm-up clicks, base = probit(rank(u.v))
sph = f"{R}/data/sphfit_c{C}_k24_lw.npy"; Vs = np.load(sph).astype(np.float32); say(f"loaded {sph} {Vs.shape}")
huA = np.repeat(T["e_user"].astype(np.int64), np.diff(ho)); mw = T["h_ts"] < T0
kk = np.unique((huA[mw] * NI + T["h_item"][mw]) * (1 << 22) + (T["h_ts"][mw] - T0 + 30 * DAY) // 60)
wu_np = kk // (NI * (1 << 22)); wi_np = (kk // (1 << 22)) % NI
mc = m & (T["r_click"] == 1)
cu, ci = np.r_[T["r_user"][mc].astype(np.int64), wu_np], np.r_[T["r_item"][mc].astype(np.int64), wi_np]
Su = np.zeros((NU, Vs.shape[1]), np.float64); np.add.at(Su, cu, Vs[ci]); ncu = np.bincount(cu, minlength=NU)
Um = (Su / np.maximum(ncu, 1)[:, None]).astype(np.float32)
uv = (Um[tu] * Vs[ti]).sum(1).astype(np.float64)
base = norm.ppf(rankdata(uv) / (len(uv) + 1))
print(f"base u.v: clicks used {len(cu):,} (pre-C rows {mc.sum():,} + warm-up {len(wu_np):,}); target users with no click {int((ncu[tu[::10]] == 0).sum()):,} events")
print(f"base standalone: global AUC {AUC(y, base):.5f}, within AUC {within_auc(base, y):.5f}")

# ---------------- joint MAP b14 OUTER 2 (fm_b2_joint.py logic), events ts < C + warm-up h_ts < T0
B = 14.0; OUTER = 2; c0 = 3.5
V = torch.from_numpy(Vs.copy())
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(ets < C)
eu = torch.from_numpy(T["e_user"][pe].astype(np.int64)); Ce = torch.from_numpy(cand[pe].astype(np.int64))
Ye = torch.from_numpy(yev[pe].astype(np.float32)); Cf = Ce.reshape(-1)
wu, wi = torch.from_numpy(wu_np), torch.from_numpy(wi_np)
nev = torch.bincount(eu, minlength=NU).float(); nimp = torch.bincount(Cf, minlength=NI).float()
Lu = B ** 2 * (0.5 * nev + 1e-3); Li = B ** 2 * (0.25 * nimp + 1e-3)
print(f"joint fit data: events ts < C {len(pe):,}, warm-up clicks {len(wu_np):,}")


def probs(U, V):
    z = B * torch.einsum("ed,ekd->ek", U[eu], V[Ce])
    lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c0)], 1), 1)
    return z, lse, torch.exp(z - lse[:, None])


def ll(U, V):
    z, lse, _ = probs(U, V)
    return float((Ye * z).sum() - lse.sum() + B * (U[wu] * V[wi]).sum())


def step_block(U, V, which, iters=150):
    X = (U if which == "u" else V).clone(); Xp = X.clone(); tk = 1.0
    for _ in range(iters):
        tn = (1 + (1 + 4 * tk * tk) ** 0.5) / 2; Yb = X + ((tk - 1) / tn) * (X - Xp); tk = tn
        Uc, Vc = (Yb, V) if which == "u" else (U, Yb)
        z, lse, p = probs(Uc, Vc); r = (Ye - p)
        if which == "u":
            g = B * torch.zeros(NU, 8).index_add_(0, eu, (r[:, :, None] * Vc[Ce]).sum(1)) + B * torch.zeros(NU, 8).index_add_(0, wu, Vc[wi])
            Xn = Yb + g / Lu[:, None]
        else:
            g = B * torch.zeros(NI, 8).index_add_(0, Cf, (r[:, :, None] * Uc[eu][:, None, :]).reshape(-1, 8)) + B * torch.zeros(NI, 8).index_add_(0, wi, Uc[wu])
            Xn = Yb + g / Li[:, None]
        Xn = Xn / torch.clamp(Xn.norm(dim=1, keepdim=True), min=1.0); Xp, X = X, Xn
    return X


S0 = torch.zeros(NU, 8).index_add_(0, wu, V[wi]) + torch.zeros(NU, 8).index_add_(0, eu, (Ye[:, :, None] * V[Ce]).sum(1))
U = S0 / (S0.norm(dim=1, keepdim=True) + 1e-9)
tut, tit = torch.from_numpy(tu), torch.from_numpy(ti)
for it in range(OUTER):
    U = step_block(U, V, "u"); say(f"outer {it} after U: loglik {ll(U, V):.0f}")
    V = step_block(U, V, "v"); say(f"outer {it} after V: loglik {ll(U, V):.0f}")
    Un = U / (U.norm(dim=1, keepdim=True) + 1e-9); Vn = V / (V.norm(dim=1, keepdim=True) + 1e-9)
    j14 = (Un[tut] * Vn[tit]).sum(1).numpy().astype(np.float64)
    print(f"   joint dir within {within_auc(j14, y):.4f} global {AUC(y, j14):.4f}", flush=True)
nz = int((U.norm(dim=1)[tut] < 1e-6).sum()); print(f"target rows with zero U: {nz:,}")
if D == 4 and np.array_equal(rows, np.load(f"{R}/data/fm_pool_rva.npy")):
    ref = np.load(f"{R}/data/fm_joint_b14_va.npy")
    print(f"C4 CHECK j14 vs data/fm_joint_b14_va.npy: corr {np.corrcoef(j14, ref)[0, 1]:.8f}, max abs diff {np.abs(j14 - ref).max():.2e}, "
          f"within AUC {within_auc(j14, y):.5f} vs {within_auc(ref, y):.5f}")

np.savez(f"{R}/data/fm_f6_c{D}.npz", rows=rows, ev=tgt, y=y, base=base, uv=uv, old=old.astype(np.float64), B=newB.astype(np.float64),
         j14=j14, uimp=uimp, hl=hl, dh=dh)
say(f"wrote data/fm_f6_c{D}.npz")
