#!/usr/bin/env python3
# r6b_q3436_sph.py: Q34 / Q36 cheap gate. Copy of r6b_h5_iscale.py (= sphere_fit.py production recipe) with:
#   START=prod  : ft K14 _w0.5s1t0 (production start; the control)
#   START=w1    : ft K14 _w1s1t0 (warm weight 1 fine-tune, Q36)
#   START=avg4  : 4-seed (_w0.5s1t0, _seed1..3) aligned average on the 8-sphere (Q34, r7 ftseeds recipe)
#   --warm_out 1: warm-up pseudo-slates get an outside option c0 + c1 * z_u (z_u = user's pre-cutoff logged has-click
#                 logit, shrunk; post-T0 logged events only) (Q36)
# Writes only data/q3436/: fitted V and per-row taste columns for the pt2tsf20_Rva rows (sph q.v, skip-Rocchio, and
# no-skip), plus the start vectors' columns. Leak: pre-cutoff clicks/skips only, as in production.
# Saves nothing into data/ unless --save 1. --uhalf h trains on users of one hash half only (split-half check).
"""Sphere fit that trains items the way the pipeline scores them (issue #23 pt2, sphere focus).

The pipeline's fine-tune learns item vectors against mean(V[last-20 history]) on clicked events only, then projects
them to the 8-sphere; scoring uses the full pre-cutoff click log with Rocchio skips. Here the item vectors live on the
8-sphere throughout and are fitted against the scoring-time user:

  q_e   = mean of clicked-item vectors in the user's pre-cutoff log, minus this event's own click (leave-one-out)
          - alpha * ns/(ns+50) * mean of skipped-item vectors, minus this event's own skips
  U_k   = beta * q_e . v_k + gamma * repeat_k            (10 candidates)
  U_0   = c0                                             (no click; only on logged events)

Logged events before the cutoff (clicked and no-click, an 11-way softmax) plus warm-up clicks as pseudo-events (the
clicked item against 9 companions drawn by impression rate, conditional on a click). Adam on V, projected back to unit
length after every step; early stopping on the last day before the cutoff (held out of training).

  VAL_DAY=4 K_SVD=14 python sphere_fit.py [--init base|warm] [--epochs 60] [--lr 0.003] [--warm_w 0.5] [--noclick 1]
Reports within-event AUC on each user's first event in [cutoff, day 7) with the same scorer for the start vectors.
"""
import argparse
import os
import time

import numpy as np
import torch

import pipeline as P

ap = argparse.ArgumentParser()
ap.add_argument("--init", default="warm")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--lr", type=float, default=0.003)
ap.add_argument("--batch", type=int, default=20000)
ap.add_argument("--warm_w", type=float, default=0.5)
ap.add_argument("--noclick", type=int, default=1)
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--prior", type=float, default=0.0, help="pull toward the start vectors: prior * (1 - v . v0) per item")
ap.add_argument("--tag", default="")
ap.add_argument("--ucu", type=float, default=0.0, help=">0: per-user no-click offsets with this L2 penalty")
ap.add_argument("--dev", default="lastday", help="lastday | random")
ap.add_argument("--xfit", type=int, default=0, help="1: users for a fold-f event are built only from the other fold's clicks/skips")
ap.add_argument("--fixbeta", type=float, default=0.0, help=">0: freeze beta at this value")
ap.add_argument("--unoise", type=float, default=0.0, help=">0: average the loss over 4 users jittered by this relative sd")
ap.add_argument("--iscale", type=float, default=0.0)
ap.add_argument("--save", type=int, default=0)
ap.add_argument("--warm_out", type=int, default=0)
ap.add_argument("--uhalf", type=int, default=-1)
ap.add_argument("--swa", type=int, default=0, help=">0: average V over epochs from this one on (renormalised); stop on the average's dev")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("N_THREADS", 12))); torch.manual_seed(0)
rng = np.random.default_rng(0)
t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)

vd = int(os.environ.get("VAL_DAY", 4)); c = P.T0 + vd * P.DAY; dev_lo = c - P.DAY
NI, NU, T = P.NI, P.NU, P.T

# ---- start vectors: the pipeline's fine-tune at this cutoff, projected to the 8-sphere
KS = int(os.environ.get("K_SVD", 14)); ROWC = f"r{P.SVD_ROW}_c{P.SVD_COL}"
START = os.environ.get("START", "prod")
def proj8(f):
    V = np.load(f)["V"]; Vc = V - V.mean(0)
    V = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T
    return (V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)).astype(np.float64)
ftb = f"{P.DATA}/ft_c{c}_k{KS}_{ROWC}_e8"
if START == "avg4":
    _imp = np.bincount(np.r_[T["r_item"], P.E["r_item"]], minlength=NI).astype(np.float64)
    wimp = np.sqrt(_imp + 1)[:, None]
    Vs = [proj8(f"{ftb}_w0.5s1t0{sfx}.npz") for sfx in ("", "_seed1", "_seed2", "_seed3")]
    acc = Vs[0].copy()
    for Vx in Vs[1:]:
        Uo, _, Wt = np.linalg.svd((Vx * wimp).T @ (Vs[0] * wimp)); Ra = Uo @ Wt   # orthogonal Procrustes Vx -> Vs[0]
        Va = Vx @ Ra; say(f"seed vs 0 after alignment: cos {(Va * Vs[0]).sum(1).mean():.4f}"); acc += Va
    V0 = (acc / np.linalg.norm(acc, axis=1, keepdims=True)).astype(np.float32); ftf = "avg4 of " + ftb
else:
    ftf = f"{ftb}_w1s1t0.npz" if START == "w1" else f"{ftb}_w0.5s1t0.npz"
    V0 = proj8(ftf).astype(np.float32)
say(f"start: {START} {ftf}")

# ---- logs before the cutoff
pre = P.L_ts < c
cu, ci, cts = P.L_u[pre].astype(np.int64), P.L_i[pre].astype(np.int64), P.L_ts[pre]
ncl = np.bincount(cu, minlength=NU).astype(np.float32)
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"].astype(np.int64); ets = T["e_ts"]
H, _, _ = P.padded_hist(T, np.arange(len(ets)))
rep = (H[:, None, :] == cand[:, :, None]).any(2).astype(np.float32)
pre_ev = np.flatnonzero(ets < c)
sk_m = (yev[pre_ev] == 0)
su = np.repeat(eu[pre_ev], 10).reshape(-1, 10)[sk_m]; si = cand[pre_ev][sk_m]
nsk = np.bincount(su, minlength=NU).astype(np.float32)
has = yev.max(1) > 0
cpos = np.where(has, yev.argmax(1), -1)

if a.dev == "random":  # a random 15% of pre-cutoff events (works at every cutoff, incl. day 1)
    dmask = np.random.default_rng(1).random(len(pre_ev)) < 0.15
else:                  # the last day before the cutoff
    dmask = ets[pre_ev] >= dev_lo
tr_ev, dv_ev = pre_ev[~dmask], pre_ev[dmask]
if a.uhalf >= 0:
    uh = lambda uu: ((uu * 2654435761) >> 9) % 2 == a.uhalf
    tr_ev, dv_ev = tr_ev[uh(eu[tr_ev])], dv_ev[uh(eu[dv_ev])]
if not a.noclick:
    tr_ev = tr_ev[has[tr_ev]]
# warm-up pseudo-events: (user, clicked item) with 9 companions by impression rate
wm = cts < P.T0
imp = np.bincount(np.r_[T["r_item"], P.E["r_item"]], minlength=NI).astype(np.float64)
w_u, w_i = cu[wm], ci[wm]
if a.uhalf >= 0:
    _k = uh(w_u); w_u, w_i = w_u[_k], w_i[_k]
w_c = np.c_[w_i, rng.choice(NI, size=(len(w_i), 9), p=imp / imp.sum())]
say(f"train events {len(tr_ev):,} ({has[tr_ev].mean():.3f} clicked), dev {len(dv_ev):,}, warm-up {len(w_u):,}")

fold_of = lambda u, t: ((u * 2654435761 + (t // 60) * 40503) >> 7) & 1   # deterministic split per (user, minute)
c_f = fold_of(cu, cts); s_f = fold_of(su, np.repeat(ets[pre_ev], 10).reshape(-1, 10)[sk_m])
e_f = fold_of(eu, ets); w_f = c_f[wm]

tt = lambda x: torch.as_tensor(x)
cu_t, ci_t, su_t, si_t = tt(cu), tt(ci), tt(su), tt(si)
ncl_t, nsk_t = tt(ncl), tt(nsk)
V = torch.nn.Parameter(tt(V0.copy())); V0_t = tt(V0)
beta = torch.nn.Parameter(torch.tensor(a.fixbeta if a.fixbeta > 0 else 4.0), requires_grad=a.fixbeta <= 0); gam = torch.nn.Parameter(torch.tensor(0.3))
c0 = torch.nn.Parameter(torch.tensor(1.0)); c1 = torch.nn.Parameter(torch.tensor(0.5)); alpha = torch.nn.Parameter(torch.tensor(0.8))
LS = torch.nn.Parameter(torch.zeros(NI))  # H5: per-item log utility scale
cu_off = torch.nn.Parameter(torch.zeros(NU))  # per-user no-click offset around c0 (used when --ucu > 0)
opt_v = torch.optim.Adam([V], lr=a.lr); opt_s = torch.optim.Adam([beta, gam, c0, c1, alpha, cu_off] + ([LS] if a.iscale > 0 else []), lr=0.01)


cf_t, sf_t = tt(c_f), tt(s_f)
_nev = np.bincount(eu[tr_ev], minlength=NU).astype(np.float64); _nh = np.bincount(eu[tr_ev], has[tr_ev].astype(float), minlength=NU)
_r = (_nh + 5 * _nh.sum() / _nev.sum()) / (_nev + 5); zu_t = tt((np.log(_r / (1 - _r)) - np.log(_r / (1 - _r)).mean()).astype(np.float32))
ncl_f = [tt(np.bincount(cu[c_f == f], minlength=NU).astype(np.float32)) for f in (0, 1)]
nsk_f = [tt(np.bincount(su[s_f == f], minlength=NU).astype(np.float32)) for f in (0, 1)]


def sums():
    if a.xfit:  # per-fold sums: index [fold]
        Q = [torch.zeros(NU, 8).index_add_(0, cu_t[cf_t == f], V[ci_t[cf_t == f]]) for f in (0, 1)]
        S = [torch.zeros(NU, 8).index_add_(0, su_t[sf_t == f], V[si_t[sf_t == f]]) for f in (0, 1)]
        return Q, S
    Q = torch.zeros(NU, 8).index_add_(0, cu_t, V[ci_t])
    S = torch.zeros(NU, 8).index_add_(0, su_t, V[si_t])
    return Q, S


def user_x(Q, S, u, f):
    """Cross-fitted user: built from the other fold only (this event's own click and skips are in fold f)."""
    out = torch.zeros(len(u), 8)
    for g in (0, 1):
        m = f == g
        if m.any():
            o = 1 - g; uu = u[m]
            qc = Q[o][uu] / ncl_f[o][uu].clamp(min=1)[:, None]
            ns = nsk_f[o][uu]
            out[m] = qc - alpha * (ns / (ns + 50))[:, None] * (S[o][uu] / ns.clamp(min=1)[:, None])
    return out


def jitter(q):
    """S=4 users per event, each q + unoise * |q| * N(0, I/8); returns (4B, 8)."""
    if a.unoise <= 0:
        return q, 1
    e = torch.randn(4, *q.shape) * (a.unoise * q.norm(dim=1, keepdim=True) / np.sqrt(8))
    return (q[None] + e).reshape(-1, 8), 4


def user_q(Q, S, u, own_click, own_skips):
    """Leave-this-event-out Rocchio user: own_click (B,) item or -1; own_skips (B, 10) items or -1."""
    n = ncl_t[u] - (own_click >= 0).float()
    qc = Q[u] - torch.where((own_click >= 0)[:, None], V[own_click.clamp(min=0)], torch.zeros(1, 8))
    qc = qc / n.clamp(min=1)[:, None]
    m = (own_skips >= 0).float()
    ns = nsk_t[u] - m.sum(1)
    qs = S[u] - (V[own_skips.clamp(min=0)] * m[:, :, None]).sum(1)
    qs = qs / ns.clamp(min=1)[:, None]
    return qc - alpha * (ns / (ns + 50))[:, None] * qs


def logged_loss(Q, S, ev, reduce=True):
    e = tt(ev); u = tt(eu[ev]); C = tt(cand[ev]); cp = tt(cpos[ev])
    own_click = torch.where(cp >= 0, C[torch.arange(len(ev)), cp.clamp(min=0)], torch.full_like(cp, -1))
    own_sk = torch.where(tt(yev[ev] == 0), C, torch.full_like(C, -1))
    q = user_x(Q, S, u, tt(e_f[ev])) if a.xfit else user_q(Q, S, u, own_click, own_sk)
    q, k = jitter(q) if reduce else (q, 1)
    Ck = C.repeat(k, 1); rp = tt(rep[ev]).repeat(k, 1)
    z = beta * torch.exp(LS[Ck]) * torch.einsum("bd,bkd->bk", q, V[Ck]) + gam * rp
    nc = c0 + (cu_off[u].repeat(k) if a.ucu > 0 else 0.0)
    z = torch.cat([z, (nc * torch.ones(len(z))).reshape(-1, 1)], 1)
    tgt = torch.where(cp >= 0, cp, torch.full_like(cp, 10)).repeat(k)
    l = torch.nn.functional.cross_entropy(z, tgt, reduction="mean" if reduce else "none")
    return l


def warm_loss(Q, S, idx):
    u = tt(w_u[idx]); C = tt(w_c[idx])
    q = user_x(Q, S, u, tt(w_f[idx])) if a.xfit else user_q(Q, S, u, C[:, 0], torch.full_like(C, -1))
    q, k = jitter(q)
    z = beta * torch.exp(LS[C.repeat(k, 1)]) * torch.einsum("bd,bkd->bk", q, V[C.repeat(k, 1)])
    if a.warm_out:   # Q36: the real warm-up slate had a no-click option; per-user prior from logged has-click rate
        z = torch.cat([z, (c0 + c1 * zu_t[u].repeat(k)).reshape(-1, 1)], 1)
    return torch.nn.functional.cross_entropy(z, torch.zeros(len(z), dtype=torch.long))


# ---- validation scorer (same for start and fitted vectors): full log, no leave-out
vevs = P.first_events(c, P.T0 + 7 * P.DAY)
vok = has[vevs]; vev = vevs[vok]


@torch.no_grad()
def within(Vt, skip=True, al=None, ls=None):
    if len(vev) == 0:
        return float("nan")
    Q = torch.zeros(NU, 8).index_add_(0, cu_t, Vt[ci_t]) / ncl_t.clamp(min=1)[:, None]
    if skip:
        S = torch.zeros(NU, 8).index_add_(0, su_t, Vt[si_t]) / nsk_t.clamp(min=1)[:, None]
        Q = Q - (float(alpha) if al is None else al) * (nsk_t / (nsk_t + 50))[:, None] * S
    s = torch.einsum("bd,bkd->bk", Q[tt(eu[vev])], Vt[tt(cand[vev])])
    if ls is not None:
        s = s * torch.exp(ls[tt(cand[vev])])
    s = s.numpy()
    yy = yev[vev]; sc = s[yy == 1][:, None]
    return ((((s < sc).sum(1) + 0.5 * ((s == sc).sum(1) - 1)) / 9)).mean()


say(f"start vectors: within {within(V0_t, al=0.8):.4f} (no skips {within(V0_t, False):.4f})")
best, bad, bestV, bestL = np.inf, 0, V.detach().clone(), LS.detach().clone()
nW = len(w_u); nL = len(tr_ev)
for ep in range(a.epochs):
    pl = rng.permutation(nL); pw = rng.permutation(nW)
    steps = int(np.ceil((nL + nW) / a.batch)); bl, bw = int(np.ceil(nL / steps)), int(np.ceil(nW / steps))
    tot = 0.0
    for s in range(steps):
        Q, S = sums()
        loss = logged_loss(Q, S, tr_ev[pl[s * bl:(s + 1) * bl]])
        if a.warm_w > 0:
            loss = loss + a.warm_w * (nW / nL) * warm_loss(Q, S, pw[s * bw:(s + 1) * bw])
        if a.ucu > 0:
            loss = loss + a.ucu * (cu_off ** 2).mean()
        if a.iscale > 0:
            loss = loss + a.iscale * (LS ** 2).sum() / nL
        if a.prior > 0:
            loss = loss + a.prior * (1 - (V * V0_t).sum(1)).mean()
        opt_v.zero_grad(); opt_s.zero_grad(); loss.backward(); opt_v.step(); opt_s.step()
        with torch.no_grad():
            V /= V.norm(dim=1, keepdim=True).clamp(min=1e-9)
        tot += float(loss.detach())
    with torch.no_grad():
        Q, S = sums(); dl = float(logged_loss(Q, S, dv_ev))
    say(f"epoch {ep + 1:3d}: train {tot / steps:.4f}  dev {dl:.5f}  beta {float(beta):.2f} gamma {float(gam):.2f} "
        f"c0 {float(c0):.2f} alpha {float(alpha):.2f}  ls sd {float(LS.std()):.3f}  val within {within(V.detach(), ls=LS.detach()):.4f}")
    candV = V.detach().clone(); candL = LS.detach().clone()
    if a.swa > 0 and ep + 1 >= a.swa:
        n_avg = ep + 2 - a.swa
        swaV = candV if n_avg == 1 else swaV + (candV - swaV) / n_avg
        candV = swaV / swaV.norm(dim=1, keepdim=True).clamp(min=1e-9)
        with torch.no_grad():   # dev of the average, scored with the averaged vectors in place
            V_live = V.detach().clone(); V.copy_(candV)
            Q, S = sums(); dl = float(logged_loss(Q, S, dv_ev)); V.copy_(V_live)
        say(f"           swa over {n_avg}: dev {dl:.5f}  val within {within(candV):.4f}")
    elif a.swa > 0:
        continue   # before averaging starts, don't stop or keep a best
    if dl < best - 1e-5:
        best, bad, bestV, bestL = dl, 0, candV, candL
    else:
        bad += 1
        if bad >= a.patience:
            break
cnt = np.bincount(ci, minlength=NI)
say(f"H5 iscale {a.iscale}: best dev {best:.5f}: val within with scales {within(bestV, ls=bestL):.4f}, same V without scales {within(bestV):.4f}; ls sd {float(bestL.std()):.4f}, sd over items with >=8 clicks {float(bestL[torch.as_tensor(cnt >= 8)].std()):.4f}")
say(f"best dev {best:.5f}: val within {within(bestV):.4f} (alpha 0.8: {within(bestV, al=0.8):.4f}, no skips {within(bestV, False):.4f}) vs start {within(V0_t, al=0.8):.4f} (no skips {within(V0_t, False):.4f})")
os.makedirs("data/q3436", exist_ok=True)
tag = f"{START}_ww{a.warm_w}_wo{a.warm_out}{a.tag}"
np.save(f"data/q3436/V_{tag}.npy", bestV.numpy())
Rr = np.load("data/pt2tsf20_Rva.npy"); r_ev_ = T["r_ev"][Rr].astype(np.int64)
ru = T["r_user"][Rr].astype(np.int64); ri = T["r_item"][Rr].astype(np.int64)


@torch.no_grad()
def rowcols(Vt, al):
    Qc = torch.zeros(NU, 8).index_add_(0, cu_t, Vt[ci_t]) / ncl_t.clamp(min=1)[:, None]
    S = torch.zeros(NU, 8).index_add_(0, su_t, Vt[si_t]) / nsk_t.clamp(min=1)[:, None]
    Qs = Qc - al * (nsk_t / (nsk_t + 50))[:, None] * S
    return ((Qs[tt(ru)] * Vt[tt(ri)]).sum(1).numpy(), (Qc[tt(ru)] * Vt[tt(ri)]).sum(1).numpy())


s1, s0 = rowcols(bestV, float(alpha)); t1, t0_ = rowcols(V0_t, 0.8)
np.savez(f"data/q3436/cols_{tag}.npz", sph=s1.astype(np.float32), sph_ns=s0.astype(np.float32),
         start=t1.astype(np.float32), start_ns=t0_.astype(np.float32))
say(f"saved data/q3436/V_{tag}.npy and cols_{tag}.npz ({len(Rr):,} rows)")
