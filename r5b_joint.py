#!/usr/bin/env python3
"""Round 5b, H2: full-information joint fit of the generator with FREE user vectors.

Unknowns: U (NU,8) and V (NI,8) on the unit sphere, per-user no-click c_u (prior N(c0, s^2)), beta, gamma.
Likelihood: every pre-cutoff logged event as an exact 11-way softmax (10 candidates + no click), plus warm-up clicks
as forced choices against 9 companions drawn by impression rate (weight WARM_W). Adam, renormalise after each step.
Scored standalone on each user's first event at or after the cutoff (VAL_DAY=4): global / within / event AUC.
On a twin (DATA_DIR=data/twin_b5.75) it also reports cos-to-truth for U and V.

  VAL_DAY=4 DATA_DIR=data/twin_b5.75 INIT=pipe FIXB=5.75 python r5b_joint.py
Env: INIT pipe|rand, FIXB (0 = learn beta), EPOCHS, LR, WARM_W, BATCH, LAMC (weight of c_u prior), OUT (save tag)
"""
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time()
say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
env = os.environ.get
DATA = env("DATA_DIR", "data"); VD = int(env("VAL_DAY", 4)); INIT = env("INIT", "pipe")
FIXB = float(env("FIXB", 0)); EPOCHS = int(env("EPOCHS", 30)); LR = float(env("LR", 0.005))
WARM_W = float(env("WARM_W", 0.5)); BATCH = int(env("BATCH", 20000)); LAMC = float(env("LAMC", 1.0))
DEVSTOP = int(env("DEVSTOP", 1))
torch.set_num_threads(int(env("N_THREADS", 12))); torch.manual_seed(0); rng = np.random.default_rng(0)
DAY, T0 = 86400, 1737331200; c = T0 + VD * DAY
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz"); meta = np.load(f"{DATA}/meta.npz")
NU, NI = int(meta["n_users"]), int(meta["n_items"])
truth = np.load(f"{DATA}/truth.npz") if os.path.exists(f"{DATA}/truth.npz") else None

r_ev, r_item, r_click = T["r_ev"], T["r_item"], T["r_click"]
eu = T["e_user"].astype(np.int64); ets = T["e_ts"]; hoff = T["h_off"]
o = np.argsort(r_ev, kind="stable"); inv = np.empty_like(o); inv[o] = np.arange(len(o))
cand = r_item[o].reshape(-1, 10).astype(np.int64); yev = r_click[o].reshape(-1, 10)
nE = len(ets)
# repeat flag: candidate in the event's own last-20 history
rep = np.zeros((nE, 10), np.float32)
hl = np.diff(hoff)
h_ev = np.repeat(np.arange(nE), hl)
hk = np.unique(h_ev.astype(np.int64) * NI + T["h_item"])
ck = (np.arange(nE)[:, None].astype(np.int64) * NI + cand)
rep[:] = np.isin(ck, hk)
has = yev.max(1) > 0; tgt = np.where(has, yev.argmax(1), 10)

# click log (dedup) for warm-up evidence
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
key = np.unique((hu.astype(np.int64) * NI + hi) * 2 ** 21 + (hts - hts.min()) // 60)
L_u = (key // 2 ** 21) // NI; L_i = (key // 2 ** 21) % NI; L_ts = (key % 2 ** 21) * 60 + hts.min()
wm = L_ts < T0
w_u, w_i = L_u[wm], L_i[wm]
imp = np.bincount(np.r_[r_item, E["r_item"]], minlength=NI).astype(np.float64)
w_c = np.c_[w_i, rng.choice(NI, size=(len(w_i), 9), p=imp / imp.sum())]

pre = np.flatnonzero(ets < c)
dmask = ets[pre] >= c - DAY
tr_ev, dv_ev = (pre[~dmask], pre[dmask]) if DEVSTOP else (pre, pre[dmask])
vev = np.flatnonzero(ets >= c)
_, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
vev = vev[ets[vev] < T0 + 7 * DAY]
say(f"{DATA}: train ev {len(tr_ev):,} dev {len(dv_ev):,} warm {len(w_u):,} val ev {len(vev):,}")

unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
# ---- init
if INIT == "pipe":
    sp = f"{DATA}/sphfit_c{c}_k14_prod.npy"
    if os.path.exists(sp):
        V0 = np.load(sp)
    else:
        Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0)
        V0 = Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T
    V0 = unit(V0).astype(np.float32)
    say(f"init V from {'sphfit' if os.path.exists(sp) else 'ft'}")
else:
    V0 = unit(rng.standard_normal((NI, 8))).astype(np.float32)
# Rocchio user from pre-cutoff clicks (log < c) minus skips
pl = L_ts < c
Qa = np.zeros((NU, 8)); np.add.at(Qa, L_u[pl], V0[L_i[pl]])
sk = (yev[pre] == 0); su = np.repeat(eu[pre], 10).reshape(-1, 10)[sk]; si = cand[pre][sk]
Qb = np.zeros((NU, 8)); np.add.at(Qb, su, V0[si])
nc = np.bincount(L_u[pl], minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]
U0 = Qa / np.maximum(nc, 1) - 0.8 * (ns / (ns + 50)) * Qb / np.maximum(ns, 1)
U0 = np.where(np.linalg.norm(U0, axis=1, keepdims=True) > 1e-6, unit(U0), unit(rng.standard_normal((NU, 8)))).astype(np.float32)
if INIT == "rand":
    U0 = unit(rng.standard_normal((NU, 8))).astype(np.float32)

tt = torch.as_tensor
U = torch.nn.Parameter(tt(U0.copy())); V = torch.nn.Parameter(tt(V0.copy()))
lb = torch.nn.Parameter(torch.tensor(np.log(FIXB if FIXB > 0 else 4.0), dtype=torch.float32), requires_grad=FIXB <= 0)
gam = torch.nn.Parameter(torch.tensor(0.4)); c0 = torch.nn.Parameter(torch.tensor(3.0))
cu = torch.nn.Parameter(torch.zeros(NU)); lsc = torch.nn.Parameter(torch.tensor(np.log(0.6), dtype=torch.float32))
opt = torch.optim.Adam([U, V], lr=LR); opt2 = torch.optim.Adam([lb, gam, c0, cu, lsc], lr=0.02)
C_t, R_t, Y_t, eu_t = tt(cand), tt(rep), tt(tgt), tt(eu)
wu_t, wc_t = tt(w_u), tt(w_c)
nU_ev = np.bincount(eu[tr_ev], minlength=NU).astype(np.float32) + 1


def logits(ev, Uu=None, Vv=None):
    Uu = U if Uu is None else Uu; Vv = V if Vv is None else Vv
    e = tt(ev); u = eu_t[e]
    z = torch.exp(lb) * torch.einsum("bd,bkd->bk", Uu[u], Vv[C_t[e]]) + gam * R_t[e]
    return torch.cat([z, (c0 + cu[u])[:, None]], 1)


def nll(ev):
    return torch.nn.functional.cross_entropy(logits(ev), Y_t[tt(ev)])


@torch.no_grad()
def evaluate(tag):
    z = logits(vev); p = torch.softmax(z, 1)[:, :10].numpy(); yy = yev[vev]
    s = z[:, :10].numpy(); hv = yy.max(1) > 0
    sc = s[hv][yy[hv] == 1][:, None]
    win = (((s[hv] < sc).sum(1) + 0.5 * ((s[hv] == sc).sum(1) - 1)) / 9).mean()
    out = f"{tag}: global {AUC(yy.ravel(), p.ravel()):.5f} within {win:.4f} event {AUC(hv, p.sum(1)):.4f}"
    if truth is not None:
        out += f"  cosV {(unit(V.numpy()) * truth['V']).sum(1).mean():.4f} cosU {(unit(U.numpy()) * truth['U']).sum(1).mean():.4f}"
    out += f"  beta {float(torch.exp(lb)):.2f} gam {float(gam):.2f} c0 {float(c0):.2f} sd_c {float(torch.exp(lsc)):.2f}"
    say(out)
    return p


evaluate("init")
nT, nW = len(tr_ev), len(w_u); best, bad = np.inf, 0
for ep in range(EPOCHS):
    pe = rng.permutation(tr_ev); pw = rng.permutation(nW)
    steps = int(np.ceil(nT / BATCH)); bw = int(np.ceil(nW / steps)); tot = 0
    for s in range(steps):
        b = pe[s * BATCH:(s + 1) * BATCH]
        loss = nll(b)
        if WARM_W > 0:
            wi = pw[s * bw:(s + 1) * bw]
            zw = torch.exp(lb) * torch.einsum("bd,bkd->bk", U[wu_t[wi]], V[wc_t[wi]])
            loss = loss + WARM_W * (nW / nT) * torch.nn.functional.cross_entropy(zw, torch.zeros(len(wi), dtype=torch.long))
        # c_u prior N(0, sd^2) per user, spread over the user's events
        sd = torch.exp(lsc)
        pr = (cu ** 2 / (2 * sd ** 2) + lsc).sum() / nT
        loss = loss + LAMC * pr
        opt.zero_grad(); opt2.zero_grad(); loss.backward(); opt.step(); opt2.step()
        with torch.no_grad():
            U /= U.norm(dim=1, keepdim=True).clamp(min=1e-9); V /= V.norm(dim=1, keepdim=True).clamp(min=1e-9)
        tot += float(loss)
    with torch.no_grad():
        dl = float(nll(dv_ev))
    say(f"epoch {ep + 1}: train {tot / steps:.4f} dev {dl:.5f}")
    if (ep + 1) % 2 == 0 or ep == EPOCHS - 1:
        evaluate(f"  ep{ep + 1}")
    if DEVSTOP:
        if dl < best - 1e-5:
            best, bad = dl, 0; bestUV = (U.detach().clone(), V.detach().clone(), cu.detach().clone())
        else:
            bad += 1
            if bad >= 3:
                break
if DEVSTOP:
    with torch.no_grad():
        U.copy_(bestUV[0]); V.copy_(bestUV[1]); cu.copy_(bestUV[2])
p = evaluate("final(best dev)")
if env("OUT"):
    rows = o.reshape(-1, 10)[vev].ravel()
    np.savez(f"{DATA}/r5b_joint_{env('OUT')}.npz", U=U.detach().numpy(), V=V.detach().numpy(), cu=cu.detach().numpy(),
             rows=rows, p=p.ravel(), beta=float(torch.exp(lb)), gam=float(gam), c0=float(c0))
