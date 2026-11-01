#!/usr/bin/env python3
"""Learn HOW the exposure space enters click utility: conditional logit (11-way, no-click option) with
   z_k = b_t * taste_k + b_r * rep_k + e_u^T A f_k        (A: 24x24, learned)
taste = Rocchio cosine on ft k14 sphere vectors; e_u = mean exposure factor over the user's impressions; f = exposure
item factors (impression SVD). Everything is built as of cutoff c_fit for the fitting events [c_fit, c_fit + 1 day),
and as of c_val for the VAL_DAY=4 first events. Reports within/global AUC (standalone) for taste-only vs +bilinear.

  python r5b_bilin.py [DATA_DIR]
"""
import sys

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score as AUC

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"; NU, NI = 54456, 50000; DAY, T0 = 86400, 1737331200
import os
KF = int(os.environ.get('KF', 24)); TRANS = int(os.environ.get('TRANS', 0)); PW = float(os.environ.get('PW', 0.5)); torch.manual_seed(0)
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz")
unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
rts = T["e_ts"][T["r_ev"]]
o2 = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o2].reshape(-1, 10); yev = T["r_click"][o2].reshape(-1, 10)
eu = T["e_user"].astype(np.int64); ets = T["e_ts"]; nE = len(ets); h_ev = np.repeat(np.arange(nE), np.diff(T["h_off"]))
hk = np.unique(h_ev.astype(np.int64) * NI + T["h_item"]); rep = np.isin(np.arange(nE)[:, None].astype(np.int64) * NI + cand, hk).astype(np.float32)
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
tgt = np.where(yev.max(1) > 0, yev.argmax(1), 10)


def state(c, extra=None):
    """Features as of cutoff c: exposure factors, user exposure profile, Rocchio taste (ft k14 at c).
    extra: event ids whose slates are added to the impression data (label-free, transductive)."""
    m = rts < c
    if extra is not None:
        m = m | np.isin(T["r_ev"], extra)
    key = np.unique(T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu)), (Lu, Li)), shape=(NU, NI)); r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    _, s, Vt = svds(sp.diags(1 / np.maximum(r, 1) ** PW) @ M @ sp.diags(1 / np.maximum(cc, 1) ** PW), k=KF, random_state=0)
    o = np.argsort(-s); Fi = unit(Vt[o].T * np.sqrt(s[o])).astype(np.float32)
    P = np.zeros((NU, KF)); np.add.at(P, T["r_user"][m], Fi[T["r_item"][m]])
    HW = float(os.environ.get("HISTP", 0))
    if HW > 0:   # clicked items (incl. warm-up) were also drawn by the sampler: add them to the exposure profile
        mh = hts < c; kh = np.unique(hu[mh].astype(np.int64) * NI + hi[mh])
        np.add.at(P, kh // NI, HW * Fi[kh % NI]); r = r + HW * np.bincount(kh // NI, minlength=NU)
    eU = (unit(P) * np.minimum(1, np.sqrt(r / 50))[:, None]).astype(np.float32)   # damp users with few impressions
    Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
    V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T).astype(np.float32)
    mm = hts < c; ck = np.unique(hu[mm].astype(np.int64) * NI + hi[mm])
    Q = np.zeros((NU, 8)); np.add.at(Q, ck // NI, V[ck % NI])
    pre = np.flatnonzero(ets < c); sk = yev[pre] == 0
    Qb = np.zeros((NU, 8)); np.add.at(Qb, np.repeat(eu[pre], 10).reshape(-1, 10)[sk], V[cand[pre][sk]])
    ncl = np.bincount(ck // NI, minlength=NU)[:, None]; nsk = np.bincount(np.repeat(eu[pre], 10).reshape(-1, 10)[sk], minlength=NU)[:, None]
    U = (Q / np.maximum(ncl, 1) - 0.8 * (nsk / (nsk + 50)) * Qb / np.maximum(nsk, 1)).astype(np.float32)
    return Fi, eU, V, U


def tensors(evs, st):
    Fi, eU, V, U = st
    u = eu[evs]; C = cand[evs]
    tas = np.einsum("bd,bkd->bk", U[u], V[C])
    return (torch.as_tensor(tas), torch.as_tensor(rep[evs]), torch.as_tensor(eU[u]), torch.as_tensor(Fi[C]),
            torch.as_tensor(tgt[evs]))


def logits(p, tas, rp, e, f, bil=True):
    z = p["bt"] * tas + p["br"] * rp
    if bil:
        z = z + torch.einsum("bd,de,bke->bk", e, p["A"], f)
    return torch.cat([z, p["c0"].expand(len(z), 1)], 1)


VD = int(os.environ.get("VAL_DAY", 4)); c_fit, c_val = T0 + (VD - 1) * DAY, T0 + VD * DAY
fit_ev = np.flatnonzero((ets >= c_fit) & (ets < c_val))
vev = np.flatnonzero((ets >= c_val) & (ets < T0 + 7 * DAY)); _, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
Sf, Sv = (state(c_fit, fit_ev), state(c_val, vev)) if TRANS else (state(c_fit), state(c_val))
# align the val-cutoff exposure basis to the fit-cutoff basis (SVD signs/rotations are arbitrary)
Uo, _, Wt = np.linalg.svd(Sv[0].T.astype(np.float64) @ Sf[0].astype(np.float64)); Rot = (Uo @ Wt).astype(np.float32)
print(f"  basis alignment: mean |diag| of rotation {np.abs(np.diag(Rot)).mean():.3f}", flush=True)
Sv = (unit(Sv[0] @ Rot).astype(np.float32), (Sv[1] @ Rot).astype(np.float32), Sv[2], Sv[3])
tr = tensors(fit_ev, Sf); va = tensors(vev, Sv)
print(f"{DATA}: fit events {len(fit_ev):,} (day 3, features as of day 3), val {len(vev):,}", flush=True)
res = {}
for bil in (False, True):
    p = {"bt": torch.tensor(5.0, requires_grad=True), "br": torch.tensor(0.5, requires_grad=True),
         "c0": torch.tensor([3.0], requires_grad=True), "A": torch.zeros(KF, KF, requires_grad=bil)}
    opt = torch.optim.LBFGS([v for v in p.values() if v.requires_grad], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(logits(p, *tr[:4], bil), tr[4]) + 1e-4 * (p["A"] ** 2).sum()
        l.backward(); return l
    for _ in range(3):
        opt.step(closure)
    with torch.no_grad():
        zv = logits(p, *va[:4], bil); pv = torch.softmax(zv, 1)[:, :10].numpy()
    Y = yev[vev]; hv = Y.max(1) > 0; s = zv[:, :10].numpy(); sc = s[hv][Y[hv] == 1][:, None]
    win = (((s[hv] < sc).sum(1) + 0.5 * ((s[hv] == sc).sum(1) - 1)) / 9).mean()
    res[bil] = pv
    ev_ = np.linalg.eigvalsh(((p["A"] + p["A"].T) / 2).detach().numpy()) if bil else None
    print(f"  {'taste+rep+BILINEAR' if bil else 'taste+rep         '}: val within {win:.4f} global {AUC(Y.ravel(), pv.ravel()):.5f} "
          f"bt {float(p['bt']):.2f} br {float(p['br']):.2f}" + (f"  A sym eig range [{ev_.min():.2f}, {ev_.max():.2f}] |A| {float(p['A'].norm()):.2f}" if bil else ""), flush=True)
    if bil:
        np.save(f"{DATA}/r5b_bilin_A.npy", p["A"].detach().numpy())
        print("  A diag:", np.round(np.diag(p["A"].detach().numpy()), 2).tolist())
        for nm, keep in (("only factor 0", [0]), ("factors 1-23", list(range(1, KF)))):
            A2 = torch.zeros(KF, KF); ix = torch.as_tensor(keep); A2[ix[:, None], ix[None]] = p["A"].detach()[ix[:, None], ix[None]]
            q = dict(p); q["A"] = A2
            with torch.no_grad():
                z2 = logits(q, *va[:4], True); p2 = torch.softmax(z2, 1)[:, :10].numpy()
            s2 = z2[:, :10].numpy(); sc2 = s2[hv][Y[hv] == 1][:, None]
            w2 = (((s2[hv] < sc2).sum(1) + 0.5 * ((s2[hv] == sc2).sum(1) - 1)) / 9).mean()
            print(f"    A restricted to {nm}: within {w2:.4f} global {AUC(Y.ravel(), p2.ravel()):.5f}")
        np.save(f"{DATA}/r5b_bilin_pv.npy", pv)
        with torch.no_grad():
            bsc = torch.einsum("bd,de,bke->bk", va[2], p["A"], va[3]).numpy()
        np.savez(f"{DATA}/r5b_bilin_val{os.environ.get('TAG', '')}.npz", rows=o2.reshape(-1, 10)[vev], bil=bsc, pv=pv, ptaste=res[False])
