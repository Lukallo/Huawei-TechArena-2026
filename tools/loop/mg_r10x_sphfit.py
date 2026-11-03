#!/usr/bin/env python3
"""osprey R10 copy of sphfit.py: identical except the slate-less (warm-up) pseudo-events, switched by R10_MODE:
  base    = production (9 companions by global pre-c impression rate, 10-way, no outside option)
  umix    = 9 companions drawn from the USER's own pre-c impression rows (the sampler's view of this user); global if none
  umix_nc = umix + the no-click outside option c0 in the denominator (P(j|u) = e^z_j / (e^c0 + sum over the slate))
Writes $DATA_DIR/sphfit_c{c}_k{K}_lw_r10{MODE}_w{WARM_W}.npy (never the production file).

Original docstring: Fit the 8-sphere item vectors directly against the user the pipeline scores with.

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
R10 = os.environ.get("R10_MODE", "base"); assert R10 in ("base", "umix", "umix_nc"), R10
XCU = int(os.environ.get("R10X_CU", 0)); XCOMP = os.environ.get("R10X_COMP", "own"); XWB = int(os.environ.get("R10X_WBETA", 0)); XND = int(os.environ.get("R10X_NDRAW", 1))
out = f"{os.environ.get('OUT_DIR', 'work_c5')}/sphfit_c{c}_k{P.K_SVD}_r10{R10}_w{WARM_W:g}_cu{XCU}_{XCOMP}_wb{XWB}_nd{XND}.npy"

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
# companion rates from impressions before c only (leak fix, as in Adarsh's lsphfit.py; was all train + eval)
imp = np.bincount(T["r_item"][T["r_ts"] < c], minlength=NI).astype(np.float64)
w_u, w_i = cu[wm], ci[wm]
w_c = np.c_[w_i, rng.choice(NI, size=(len(w_i), 9), p=imp / imp.sum())]
if R10 != "base":                      # the user's own exposure mix: their pre-c impression rows
    im = T["r_ts"] < c; iu = T["r_user"][im].astype(np.int64); ii = T["r_item"][im].astype(np.int64)
    oo_ = np.argsort(iu, kind="stable"); iu, ii = iu[oo_], ii[oo_]; uptr_ = np.searchsorted(iu, np.arange(NU + 1)); nimp_ = np.diff(uptr_)
    hasimp = nimp_[w_u] > 0
    draw = (rng.random((len(w_u), 9)) * np.maximum(nimp_[w_u], 1)[:, None]).astype(np.int64)
    own = ii[np.minimum(uptr_[w_u][:, None] + draw, len(ii) - 1)]
    w_c[:, 1:] = np.where(hasimp[:, None], own, w_c[:, 1:])
    log(f"  R10 {R10}: warm-up companions from the user's own exposure mix for {hasimp.mean():.3f} of slate-less clicks")
    if XND > 1 or XCOMP == "grp":
        w_u = np.repeat(w_u, XND); w_i = np.repeat(w_i, XND); hasimp = nimp_[w_u] > 0
        if XCOMP == "grp":
            sys.path.insert(0, "tools/loop"); from mg_c4_twin3_common import basis
            _, glab, _ = basis(iu, ii); glab = np.maximum(glab, 0); KG = glab.max() + 1
            ug = np.bincount(iu * KG + glab[ii], minlength=NU * KG).reshape(NU, KG).astype(float); pg = ug.sum(0) / ug.sum()
            mix = (ug + 20 * pg) / (ug.sum(1, keepdims=True) + 20); cmix = np.cumsum(mix, 1); cmix[:, -1] = 1.0
            gi = [np.flatnonzero(glab == k_) for k_ in range(KG)]; gw = [np.cumsum(imp[x] + 1e-9) for x in gi]
            gdraw = (cmix[w_u][:, None, :] < rng.random((len(w_u), 9, 1))).sum(2); gdraw = np.minimum(gdraw, KG - 1)
            own = np.empty((len(w_u), 9), np.int64)
            for k_ in range(KG):
                mk = gdraw == k_
                own[mk] = gi[k_][np.minimum(np.searchsorted(gw[k_], rng.random(mk.sum()) * gw[k_][-1]), len(gi[k_]) - 1)]
            log(f"  R10X grp: companions from the user's smoothed K{KG} group mix")
        else:
            draw = (rng.random((len(w_u), 9)) * np.maximum(nimp_[w_u], 1)[:, None]).astype(np.int64)
            own = ii[np.minimum(uptr_[w_u][:, None] + draw, len(ii) - 1)]
            own = np.where(hasimp[:, None], own, rng.choice(NI, size=(len(w_u), 9), p=imp / imp.sum()))
        w_c = np.c_[w_i, own]
log(f"sphfit c={c} K={P.K_SVD}: train events {len(tr_ev):,}, dev {len(dv_ev):,}, slate-less clicks {len(w_u):,}")

BOOT = int(os.environ.get("BOOT", 0))
WEV = np.ones(len(T["e_ts"]), np.float32); WW = np.ones(len(w_u), np.float32)
if BOOT:   # R16 weighted likelihood bootstrap: Exp(1) weights on training events and warm-up pseudo-choices
    _rb = np.random.default_rng(1000 + BOOT)
    WEV[tr_ev] = _rb.exponential(1.0, len(tr_ev)); WW = _rb.exponential(1.0, len(w_u)).astype(np.float32)
    out = out.replace(".npy", f"_wboot{BOOT}.npy")
    log(f"  R16 weighted bootstrap {BOOT}: Exp(1) weights on {len(tr_ev):,} events and {len(w_u):,} warm-up choices")
WEV_t = torch.as_tensor(WEV); WW_t = torch.as_tensor(WW)
R22O = int(os.environ.get("R22_OFF", 0)); R22S = int(os.environ.get("R22_SKW", 0))
if R22O or R22S:
    out = out.replace(".npy", f"_r22o{R22O}s{R22S}.npy")
    _gf = f"{os.environ.get('OUT_DIR', 'work_c5')}/r22_groups_c{c}.npy"
    _im = T["r_ts"] < c; _iu = T["r_user"][_im].astype(np.int64); _ii = T["r_item"][_im].astype(np.int64)
    if os.path.exists(_gf): glab = np.load(_gf)
    else:
        sys.path.insert(0, "tools/loop"); from mg_c4_twin3_common import basis
        _, glab, _ = basis(_iu, _ii); glab = np.maximum(glab, 0); np.save(_gf, glab)
    KG = int(glab.max()) + 1
    _ug = np.bincount(_iu * KG + glab[_ii], minlength=NU * KG).reshape(NU, KG).astype(np.float64); _pg = _ug.sum(0) / _ug.sum()
    _q = (_ug + 20 * _pg) / (_ug.sum(1, keepdims=True) + 20)
    LIFT_t = torch.as_tensor(np.log(_q / _pg).astype(np.float32)); GL_t = torch.as_tensor(glab)
    WSK = np.clip(1.0 / (KG * _q), 0.2, 5.0).astype(np.float32); WSK_t = torch.as_tensor(WSK)
    log(f"  R22: K{KG} groups, lift sd {float(LIFT_t.std()):.3f}, skip weight range {WSK.min():.2f}-{WSK.max():.2f} (mean {WSK.mean():.2f})")
else:
    LIFT_t = GL_t = WSK_t = None
lam = torch.nn.Parameter(torch.tensor(0.0))
tt = torch.as_tensor
cu_t, ci_t, su_t, si_t, ncl_t, nsk_t = tt(cu), tt(ci), tt(su), tt(si), tt(ncl), tt(nsk)
V = torch.nn.Parameter(tt(V0.copy()))
beta = torch.nn.Parameter(torch.tensor(4.0)); gam = torch.nn.Parameter(torch.tensor(0.3))
c0 = torch.nn.Parameter(torch.tensor(1.0)); alpha = torch.nn.Parameter(torch.tensor(0.8))
c1 = torch.nn.Parameter(torch.tensor(0.0)); betaw = torch.nn.Parameter(torch.tensor(4.0))
_n = np.bincount(eu[pre_ev], minlength=NU).astype(float); _k = np.bincount(eu[pre_ev], weights=has[pre_ev], minlength=NU)
_r0 = _k.sum() / _n.sum(); _rt = (_k + 5 * _r0) / (_n + 5); chat = np.log((1 - _rt) / _rt); chat -= chat[eu[pre_ev]].mean()
chat_t = torch.as_tensor(chat.astype(np.float32)) * float(XCU)
opt_v = torch.optim.Adam([V], lr=LR); opt_s = torch.optim.Adam([beta, gam, c0, alpha, c1, betaw, lam], lr=0.01)


if R22S:
    _wsk_cell = WSK_t[su_t, GL_t[si_t]]; nsk_t = torch.zeros(NU).index_add_(0, su_t, _wsk_cell)
def sums():
    if R22S:
        return (torch.zeros(NU, D).index_add_(0, cu_t, V[ci_t]), torch.zeros(NU, D).index_add_(0, su_t, V[si_t] * _wsk_cell[:, None]))
    return (torch.zeros(NU, D).index_add_(0, cu_t, V[ci_t]), torch.zeros(NU, D).index_add_(0, su_t, V[si_t]))


def user(Q, S, u, own_click, own_sk):
    oc = own_click >= 0
    qc = (Q[u] - torch.where(oc[:, None], V[own_click.clamp(min=0)], torch.zeros(1, D))) \
        / (ncl_t[u] - oc.float()).clamp(min=1)[:, None]
    mk = (own_sk >= 0).float()
    if R22S: mk = mk * WSK_t[u[:, None], GL_t[own_sk.clamp(min=0)]]
    ns = nsk_t[u] - mk.sum(1)
    qs = (S[u] - (V[own_sk.clamp(min=0)] * mk[..., None]).sum(1)) / ns.clamp(min=1)[:, None]
    return qc - alpha * (ns / (ns + 50))[:, None] * qs


def ev_loss(Q, S, ev):
    u = tt(eu[ev]); C = tt(cand[ev]); cp = tt(cpos[ev])
    own = torch.where(cp < 10, C[torch.arange(len(ev)), cp.clamp(max=9)], torch.full_like(cp, -1))
    q = user(Q, S, u, own, torch.where(tt(yev[ev] == 0), C, torch.full_like(C, -1)))
    z = beta * torch.einsum("bd,bkd->bk", q, V[C]) + gam * tt(rep[ev])
    if R22O: z = z + lam * LIFT_t[u[:, None], GL_t[C]]
    z = torch.cat([z, (c0 + c1 * chat_t[u])[:, None]], 1)
    return (torch.nn.functional.cross_entropy(z, cp, reduction="none") * WEV_t[tt(ev)]).mean()


def warm_loss(Q, S, idx):
    u = tt(w_u[idx]); C = tt(w_c[idx])
    q = user(Q, S, u, C[:, 0], torch.full_like(C, -1))
    z = (betaw if XWB else beta) * torch.einsum("bd,bkd->bk", q, V[C])
    if R22O: z = z + lam * LIFT_t[u[:, None], GL_t[C]]
    if R10 == "umix_nc":
        z = torch.cat([z, (c0 + c1 * chat_t[u])[:, None]], 1)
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
    log(f"  epoch {ep + 1}: dev {dl:.5f}  beta {float(beta):.2f} betaw {float(betaw):.2f} c1 {float(c1):.2f} lam {float(lam):.3f} gamma {float(gam):.2f} alpha {float(alpha):.2f}"
        f"  within {within(V.detach(), float(alpha)):.4f}  ({time.time() - t0:.0f}s)")
    if dl < best - 1e-5:
        best, bad, bestV = dl, 0, V.detach().clone()
    else:
        bad += 1
        if bad >= PATIENCE:
            break
log(f"best dev {best:.5f}: within {within(bestV, float(alpha)):.4f} vs start {within(tt(V0), 0.8):.4f}")
np.save(out, bestV.numpy()); log(f"saved {out}")
