#!/usr/bin/env python3
"""box4 J40f copy of sphfit.py with three OPT-IN knobs (all off = production code path, checked bit-for-bit vs the
production file): SF_BU=sd per-user log-temperature t_u ~ N(0, sd^2) as fit weights (Q7: U = beta*exp(t_u)*q.v);
SF_ISCALE=lam per-item log-scale ls_i, penalty lam*sum(ls^2)/n_events (H5, as r6b_h5_iscale.py; within also
reported WITH the scales, H5's metric); SF_UHALF=0|1 trains on one user hash half only (split-half c_AB).
SF_OUT overrides the output path. Run from the repo root; sys.path gets the root for pipeline.

Fit the 8-sphere item vectors directly against the user the pipeline scores with.

The pipeline fine-tunes item vectors in K_SVD dims and then projects them to the unit 8-sphere (SPH=1), so the sphere
vectors are never trained as used. Here they live on the sphere throughout:

  user q_e = mean of the user's logged clicks before c minus this event's own click (leave-one-out)
             - alpha * ns/(ns+50) * mean of the user's skipped items before c minus this event's own skips
  U_j = beta * q_e . v_j + gamma * repeat_j   (10 candidates)      U_0 = c0   (no click)
  11-way softmax on logged events before c (clicked and not), plus the slate-less logged clicks as pseudo-events
  (clicked item vs 9 companions drawn by impression rate, given a click), weight WARM_W.
Adam on V, renormalised to unit length after each step; early stopping on a random 15% of events.
Start: the pipeline's fine-tune cache for this cutoff (FT_LOGW vectors), projected as SPH=1 does.
Idea as in Adarsh's pt2 notes (SPHFIT); this is our own implementation for our FT_LOGW vectors.

  VAL_DAY=4 K_SVD=14 python sphfit.py      # writes $DATA_DIR/sphfit_c{c}_k{K}_lw.npy, reports within-event AUC
  pipeline.py SPHFIT=1 then uses that file in place of the projected sphere vectors.
"""
import os
import sys
import time

import numpy as np
import torch

sys.argv = sys.argv[:1]
sys.path.insert(0, os.getcwd())
import pipeline as P  # noqa: E402

torch.set_num_threads(int(os.environ.get("N_THREADS", 4))); torch.manual_seed(0)
EPOCHS = int(os.environ.get("SF_EPOCHS", 40)); LR = float(os.environ.get("SF_LR", 0.001))
WARM_W = float(os.environ.get("SF_WARM_W", 0.5)); PATIENCE = 3; BATCH = 20000
rng = np.random.default_rng(0)
NI, NU, T, E = P.NI, P.NU, P.T, P.E
c = int(P.T0 + float(os.environ.get("VAL_DAY", 4)) * P.DAY)
log = P.log
out = os.environ.get("SF_OUT") or f"{P.DATA}/sphfit_c{c}_k{P.K_SVD}_lw.npy"
BU = float(os.environ.get("SF_BU", 0)); ISC = float(os.environ.get("SF_ISCALE", 0)); UH = int(os.environ.get("SF_UHALF", -1))
uhalf = lambda u: ((np.asarray(u, np.int64) * 2654435761) >> 9) % 2 == UH

ftf = (f"{P.DATA}/ft_c{c}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}"
       f"{f'_lw{P.FT_LOGW:g}' if P.FT_LOGW > 0 else ''}.npz")
if not os.path.exists(ftf):
    sys.exit(f"missing {ftf} (run the pipeline with the same FT flags for this cutoff first)")
Vf = np.load(ftf)["V"]; Vc = Vf - Vf.mean(0)
V0 = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:P.SPH_D].T
V0 = (V0 / (np.linalg.norm(V0, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
D = V0.shape[1]

# ---- data before c
pre = P.L_ts < c
cu, ci, lts = P.L_u[pre].astype(np.int64), P.L_i[pre].astype(np.int64), P.L_ts[pre]
if UH >= 0:
    hk = uhalf(cu); cu, ci, lts = cu[hk], ci[hk], lts[hk]
ncl = np.bincount(cu, minlength=NU).astype(np.float32)
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"].astype(np.int64)
H, _, _ = P.padded_hist(T, np.arange(len(T["e_ts"])))
rep = (H[:, None, :] == cand[:, :, None]).any(2).astype(np.float32); del H
pre_ev = np.flatnonzero(T["e_ts"] < c)
if UH >= 0:
    pre_ev = pre_ev[uhalf(eu[pre_ev])]
skm = yev[pre_ev] == 0
su = np.repeat(eu[pre_ev], 10).reshape(-1, 10)[skm]; si = cand[pre_ev][skm]
nsk = np.bincount(su, minlength=NU).astype(np.float32)
has = yev.max(1) > 0; cpos = np.where(has, yev.argmax(1), 10)
dmask = rng.random(len(pre_ev)) < 0.15
tr_ev, dv_ev = pre_ev[~dmask], pre_ev[dmask]
# slate-less logged clicks (warm-up period) as pseudo-events
m = (T["r_click"] == 1) & (T["r_ts"] < c)
skey = np.unique((T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]) * 100000 + (T["r_ts"][m] // 60) % 100000)
lkey = (cu * NI + ci) * 100000 + (lts // 60) % 100000
wm = ~np.isin(lkey, skey)
# companion rates from impressions before c only (leak fix, as in Adarsh's lsphfit.py; was all train + eval)
imp = np.bincount(T["r_item"][T["r_ts"] < c], minlength=NI).astype(np.float64)
w_u, w_i = cu[wm], ci[wm]
w_c = np.c_[w_i, rng.choice(NI, size=(len(w_i), 9), p=imp / imp.sum())]
log(f"box4 sphfit_x BU {BU} ISCALE {ISC} UHALF {UH}"); log(f"sphfit c={c} K={P.K_SVD}: train events {len(tr_ev):,}, dev {len(dv_ev):,}, slate-less clicks {len(w_u):,}")

tt = torch.as_tensor
cu_t, ci_t, su_t, si_t, ncl_t, nsk_t = tt(cu), tt(ci), tt(su), tt(si), tt(ncl), tt(nsk)
V = torch.nn.Parameter(tt(V0.copy()))
beta = torch.nn.Parameter(torch.tensor(4.0)); gam = torch.nn.Parameter(torch.tensor(0.3))
c0 = torch.nn.Parameter(torch.tensor(1.0)); alpha = torch.nn.Parameter(torch.tensor(0.8))
TU = torch.nn.Parameter(torch.zeros(NU)); LS = torch.nn.Parameter(torch.zeros(NI))
opt_v = torch.optim.Adam([V], lr=LR); opt_s = torch.optim.Adam([beta, gam, c0, alpha] + ([TU] if BU > 0 else []) + ([LS] if ISC > 0 else []), lr=0.01)


def sums():
    return (torch.zeros(NU, D).index_add_(0, cu_t, V[ci_t]), torch.zeros(NU, D).index_add_(0, su_t, V[si_t]))


def user(Q, S, u, own_click, own_sk):
    oc = own_click >= 0
    qc = (Q[u] - torch.where(oc[:, None], V[own_click.clamp(min=0)], torch.zeros(1, D))) \
        / (ncl_t[u] - oc.float()).clamp(min=1)[:, None]
    mk = (own_sk >= 0).float(); ns = nsk_t[u] - mk.sum(1)
    qs = (S[u] - (V[own_sk.clamp(min=0)] * mk[..., None]).sum(1)) / ns.clamp(min=1)[:, None]
    return qc - alpha * (ns / (ns + 50))[:, None] * qs


def ev_loss(Q, S, ev):
    u = tt(eu[ev]); C = tt(cand[ev]); cp = tt(cpos[ev])
    own = torch.where(cp < 10, C[torch.arange(len(ev)), cp.clamp(max=9)], torch.full_like(cp, -1))
    q = user(Q, S, u, own, torch.where(tt(yev[ev] == 0), C, torch.full_like(C, -1)))
    if BU > 0 or ISC > 0:
        sc = beta * (torch.exp(TU[u])[:, None] if BU > 0 else 1.0) * (torch.exp(LS[C]) if ISC > 0 else 1.0)
        z = sc * torch.einsum("bd,bkd->bk", q, V[C]) + gam * tt(rep[ev])
    else:
        z = beta * torch.einsum("bd,bkd->bk", q, V[C]) + gam * tt(rep[ev])
    z = torch.cat([z, c0 * torch.ones(len(z), 1)], 1)
    return torch.nn.functional.cross_entropy(z, cp)


def warm_loss(Q, S, idx):
    u = tt(w_u[idx]); C = tt(w_c[idx])
    q = user(Q, S, u, C[:, 0], torch.full_like(C, -1))
    if BU > 0 or ISC > 0:
        z = beta * (torch.exp(TU[u])[:, None] if BU > 0 else 1.0) * (torch.exp(LS[C]) if ISC > 0 else 1.0) * torch.einsum("bd,bkd->bk", q, V[C])
    else:
        z = beta * torch.einsum("bd,bkd->bk", q, V[C])
    return torch.nn.functional.cross_entropy(z, torch.zeros(len(z), dtype=torch.long))


vev = P.first_events(c, P.T0 + 7 * P.DAY); vev = vev[has[vev]]


@torch.no_grad()
def within(Vt, al, ls=None):
    Q = torch.zeros(NU, D).index_add_(0, cu_t, Vt[ci_t]) / ncl_t.clamp(min=1)[:, None]
    S = torch.zeros(NU, D).index_add_(0, su_t, Vt[si_t]) / nsk_t.clamp(min=1)[:, None]
    Q = Q - al * (nsk_t / (nsk_t + 50))[:, None] * S
    s = torch.einsum("bd,bkd->bk", Q[tt(eu[vev])], Vt[tt(cand[vev])])
    s = (s * torch.exp(ls[tt(cand[vev])]) if ls is not None else s).numpy()
    sc = s[yev[vev] == 1][:, None]
    return float((((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9).mean()) if len(vev) else float("nan")


log(f"  start within {within(tt(V0), 0.8):.4f}")
best, bad, bestV = np.inf, 0, tt(V0.copy()); bestL = LS.detach().clone(); bestT = TU.detach().clone()
nL, nW = len(tr_ev), len(w_u)
t0 = time.time()
for ep in range(EPOCHS):
    pl, pw = rng.permutation(nL), rng.permutation(nW)
    steps = int(np.ceil((nL + nW) / BATCH)); bl, bw = int(np.ceil(nL / steps)), int(np.ceil(nW / steps))
    for s in range(steps):
        Q, S = sums()
        loss = ev_loss(Q, S, tr_ev[pl[s * bl:(s + 1) * bl]])
        if WARM_W > 0 and nW:
            loss = loss + WARM_W * (nW / nL) * warm_loss(Q, S, pw[s * bw:(s + 1) * bw])
        if BU > 0:
            loss = loss + (TU ** 2).sum() / (2 * BU ** 2) / nL
        if ISC > 0:
            loss = loss + ISC * (LS ** 2).sum() / nL
        opt_v.zero_grad(); opt_s.zero_grad(); loss.backward(); opt_v.step(); opt_s.step()
        with torch.no_grad():
            V /= V.norm(dim=1, keepdim=True).clamp(min=1e-9)
    with torch.no_grad():
        Q, S = sums(); dl = float(ev_loss(Q, S, dv_ev))
    log(f"  epoch {ep + 1}: dev {dl:.5f}  beta {float(beta):.2f} gamma {float(gam):.2f} alpha {float(alpha):.2f}"
        f"  within {within(V.detach(), float(alpha)):.4f}  ({time.time() - t0:.0f}s)")
    if dl < best - 1e-5:
        best, bad, bestV = dl, 0, V.detach().clone(); bestL = LS.detach().clone(); bestT = TU.detach().clone()
    else:
        bad += 1
        if bad >= PATIENCE:
            break
log(f"best dev {best:.5f}: within {within(bestV, float(alpha)):.4f} vs start {within(tt(V0), 0.8):.4f}")
if ISC > 0:
    log(f"ISCALE within WITH scales {within(bestV, float(alpha), bestL):.4f}; ls sd {float(bestL.std()):.4f}"); np.save(out[:-4] + "_ls.npy", bestL.numpy())
if BU > 0:
    log(f"BU t_u sd {float(bestT.std()):.4f} (users with events: {float(bestT[bestT != 0].std()) if (bestT != 0).any() else 0:.4f})")
np.save(out, bestV.numpy()); log(f"saved {out}")
