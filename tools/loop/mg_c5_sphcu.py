#!/usr/bin/env python3
"""Copy of Luka's sphfit.py (origin/claude-dev) for B6; one change: companion impression rates before c only.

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
import pipeline as P  # noqa: E402

torch.set_num_threads(int(os.environ.get("N_THREADS", 4))); torch.manual_seed(0)
EPOCHS = int(os.environ.get("SF_EPOCHS", 40)); LR = float(os.environ.get("SF_LR", 0.001))
WARM_W = float(os.environ.get("SF_WARM_W", 0.5)); PATIENCE = 3; BATCH = 20000
rng = np.random.default_rng(0)
NI, NU, T, E = P.NI, P.NU, P.T, P.E
c = int(P.T0 + float(os.environ.get("VAL_DAY", 4)) * P.DAY)
log = P.log
SF_CU = os.environ.get("SF_CU", "none")
QW = float(os.environ.get("SF_QITEMW", 0)); QP = float(os.environ.get("SF_QPOST", 0))
out = f"{os.environ.get('OUT_DIR', P.DATA)}/sphfit_c{c}_k{P.K_SVD}_lw_cu{SF_CU}_qw{QW:g}_qp{QP:g}.npy"

ftf = (f"{P.DATA}/ft_c{c}_k{P.K_SVD}_r{P.SVD_ROW}_c{P.SVD_COL}_e{P.FT_EPOCHS}"
       f"{f'_lw{P.FT_LOGW:g}' if P.FT_LOGW > 0 else ''}.npz")
if not os.path.exists(ftf):
    sys.exit(f"missing {ftf} (run the pipeline with the same FT flags for this cutoff first)")
Vf = np.load(ftf)["V"]; Vc = Vf - Vf.mean(0)
V0 = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:P.SPH_D].T
V0 = (V0 / (np.linalg.norm(V0, axis=1, keepdims=True) + 1e-9)).astype(np.float32)
if os.environ.get("SF_INIT"):   # C6 H4: start the sphere fit from given 8-D vectors (e.g. the sphfit+sALS average)
    V0 = np.load(os.environ["SF_INIT"]).astype(np.float32); V0 /= np.linalg.norm(V0, axis=1, keepdims=True) + 1e-9
    out = out.replace(".npy", "_init.npy")
D = V0.shape[1]

# ---- data before c
pre = P.L_ts < c
cu, ci = P.L_u[pre].astype(np.int64), P.L_i[pre].astype(np.int64)
ncl = np.bincount(cu, minlength=NU).astype(np.float32)
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"].astype(np.int64)
H, _, _ = P.padded_hist(T, np.arange(len(T["e_ts"])))
rep = (H[:, None, :] == cand[:, :, None]).any(2).astype(np.float32); del H
pre_ev = np.flatnonzero(T["e_ts"] < c)
skm = yev[pre_ev] == 0
su = np.repeat(eu[pre_ev], 10).reshape(-1, 10)[skm]; si = cand[pre_ev][skm]
nsk = np.bincount(su, minlength=NU).astype(np.float32)
has = yev.max(1) > 0; cpos = np.where(has, yev.argmax(1), 10)
dmask = rng.random(len(pre_ev)) < 0.15
tr_ev, dv_ev = pre_ev[~dmask], pre_ev[dmask]
# slate-less logged clicks (warm-up period) as pseudo-events
m = (T["r_click"] == 1) & (T["r_ts"] < c)
skey = np.unique((T["r_user"][m].astype(np.int64) * NI + T["r_item"][m]) * 100000 + (T["r_ts"][m] // 60) % 100000)
lkey = (cu * NI + ci) * 100000 + (P.L_ts[pre] // 60) % 100000
wm = ~np.isin(lkey, skey)
# B6 port: companion rates from impressions before c only (his file counted all train + eval impressions)
imp = np.bincount(T["r_item"][T["r_ts"] < c], minlength=NI).astype(np.float64)
w_u, w_i = cu[wm], ci[wm]
w_c = np.c_[w_i, rng.choice(NI, size=(len(w_i), 9), p=imp / imp.sum())]
log(f"sphfit c={c} K={P.K_SVD}: train events {len(tr_ev):,}, dev {len(dv_ev):,}, slate-less clicks {len(w_u):,}")

# E3: per-user outside-utility offset (plug-in, not a free parameter)
n_ev_u = np.bincount(eu[pre_ev], minlength=NU).astype(np.float64)
n_nc_u = np.bincount(eu[pre_ev], weights=(yev[pre_ev].max(1) == 0), minlength=NU)
r0 = n_nc_u.sum() / n_ev_u.sum(); rate = (n_nc_u + 5 * r0) / (n_ev_u + 5)
off = np.log(rate / (1 - rate)); off = off - off[eu[pre_ev]].mean()
if SF_CU == "true":
    import json
    TR = np.load(f"{P.DATA}/truth.npz"); PAR = json.loads(str(TR["params"])); tru = PAR["sigma"] * TR["ZU"]
    log(f"corr(plugin off, true c_u) over pre-event users: {np.corrcoef(off[eu[pre_ev]], tru[eu[pre_ev]])[0, 1]:.3f}")
    off = tru - tru[eu[pre_ev]].mean()
elif SF_CU == "none":
    off = np.zeros(NU)
off_t = torch.as_tensor(off.astype(np.float32))
# E2: item-reliability weights in the click query (A_i = n_i / (n_i + QW), clicks < c); E1: vMF posterior-mean length
n_i = np.bincount(ci, minlength=NI).astype(np.float64)
A_i = (n_i / (n_i + QW)) if QW > 0 else np.ones(NI)
A_t = torch.as_tensor(A_i.astype(np.float32)); wcl_t = torch.zeros(NU).index_add_(0, torch.as_tensor(cu), A_t[torch.as_tensor(ci)])
def a8(k):   # Amos-type approximation of I_4(k)/I_3(k), the 8-D vMF mean resultant length
    return k / (3.0 + torch.sqrt(k * k + 49.0))
BOOT = int(os.environ.get("BOOT", 0))
WEV = np.ones(len(T["e_ts"]), np.float32); WW = np.ones(len(w_u), np.float32)
if BOOT:   # R16 weighted likelihood bootstrap: Exp(1) weights on training events and warm-up pseudo-choices
    _rb = np.random.default_rng(1000 + BOOT)
    WEV[tr_ev] = _rb.exponential(1.0, len(tr_ev)); WW = _rb.exponential(1.0, len(w_u)).astype(np.float32)
    out = out.replace(".npy", f"_wboot{BOOT}.npy")
    log(f"  R16 weighted bootstrap {BOOT}: Exp(1) weights on {len(tr_ev):,} events and {len(w_u):,} warm-up choices")
WEV_t = torch.as_tensor(WEV); WW_t = torch.as_tensor(WW)
tt = torch.as_tensor
cu_t, ci_t, su_t, si_t, ncl_t, nsk_t = tt(cu), tt(ci), tt(su), tt(si), tt(ncl), tt(nsk)
V = torch.nn.Parameter(tt(V0.copy()))
beta = torch.nn.Parameter(torch.tensor(4.0)); gam = torch.nn.Parameter(torch.tensor(0.3))
c0 = torch.nn.Parameter(torch.tensor(1.0)); alpha = torch.nn.Parameter(torch.tensor(0.8)); scu = torch.nn.Parameter(torch.tensor(0.0))
opt_v = torch.optim.Adam([V], lr=LR); opt_s = torch.optim.Adam([beta, gam, c0, alpha, scu], lr=0.01)


def sums():
    return (torch.zeros(NU, D).index_add_(0, cu_t, V[ci_t] * A_t[ci_t, None]), torch.zeros(NU, D).index_add_(0, su_t, V[si_t]))


def user(Q, S, u, own_click, own_sk):
    oc = own_click >= 0
    aw = torch.where(oc, A_t[own_click.clamp(min=0)], torch.zeros(1))
    Sc = Q[u] - aw[:, None] * torch.where(oc[:, None], V[own_click.clamp(min=0)], torch.zeros(1, D))
    if QP > 0:   # E1 posterior mean: direction of Sc, length A8(QP |Sc|), scaled so a long coherent history ~ 1
        nS = Sc.norm(dim=1, keepdim=True).clamp(min=1e-9); qc = Sc / nS * a8(QP * nS) / a8(torch.tensor(QP * 50.0))
    else:
        qc = Sc / (wcl_t[u] - aw).clamp(min=1e-3)[:, None]
    mk = (own_sk >= 0).float(); ns = nsk_t[u] - mk.sum(1)
    qs = (S[u] - (V[own_sk.clamp(min=0)] * mk[..., None]).sum(1)) / ns.clamp(min=1)[:, None]
    return qc - alpha * (ns / (ns + 50))[:, None] * qs


def ev_loss(Q, S, ev):
    u = tt(eu[ev]); C = tt(cand[ev]); cp = tt(cpos[ev])
    own = torch.where(cp < 10, C[torch.arange(len(ev)), cp.clamp(max=9)], torch.full_like(cp, -1))
    q = user(Q, S, u, own, torch.where(tt(yev[ev] == 0), C, torch.full_like(C, -1)))
    z = beta * torch.einsum("bd,bkd->bk", q, V[C]) + gam * tt(rep[ev])
    z = torch.cat([z, (c0 + scu * off_t[u])[:, None]], 1)
    return (torch.nn.functional.cross_entropy(z, cp, reduction="none") * WEV_t[tt(ev)]).mean()


def warm_loss(Q, S, idx):
    u = tt(w_u[idx]); C = tt(w_c[idx])
    q = user(Q, S, u, C[:, 0], torch.full_like(C, -1))
    z = beta * torch.einsum("bd,bkd->bk", q, V[C])
    return (torch.nn.functional.cross_entropy(z, torch.zeros(len(z), dtype=torch.long), reduction="none") * WW_t[tt(idx)]).mean()


vev = P.first_events(c, P.T0 + 7 * P.DAY); vev = vev[has[vev]]


@torch.no_grad()
def within(Vt, al):
    Q = torch.zeros(NU, D).index_add_(0, cu_t, Vt[ci_t]) / ncl_t.clamp(min=1)[:, None]
    S = torch.zeros(NU, D).index_add_(0, su_t, Vt[si_t]) / nsk_t.clamp(min=1)[:, None]
    Q = Q - al * (nsk_t / (nsk_t + 50))[:, None] * S
    s = torch.einsum("bd,bkd->bk", Q[tt(eu[vev])], Vt[tt(cand[vev])]).numpy()
    sc = s[yev[vev] == 1][:, None]
    return float((((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9).mean()) if len(vev) else float("nan")


log(f"  start within {within(tt(V0), 0.8):.4f}")
best, bad, bestV = np.inf, 0, tt(V0.copy())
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
        opt_v.zero_grad(); opt_s.zero_grad(); loss.backward(); opt_v.step(); opt_s.step()
        with torch.no_grad():
            V /= V.norm(dim=1, keepdim=True).clamp(min=1e-9)
    with torch.no_grad():
        Q, S = sums(); dl = float(ev_loss(Q, S, dv_ev))
    log(f"  epoch {ep + 1}: dev {dl:.5f}  beta {float(beta):.2f} gamma {float(gam):.2f} alpha {float(alpha):.2f}"
        f" scu {float(scu):.2f}  within {within(V.detach(), float(alpha)):.4f}  ({time.time() - t0:.0f}s)")
    if dl < best - 1e-5:
        best, bad, bestV = dl, 0, V.detach().clone()
    else:
        bad += 1
        if bad >= PATIENCE:
            break
log(f"best dev {best:.5f}: within {within(bestV, float(alpha)):.4f} vs start {within(tt(V0), 0.8):.4f}")
np.save(out, bestV.numpy()); log(f"saved {out}")
