#!/usr/bin/env python3
"""fable-A f24n, MODE va|d6|c3 version = box3_r170_f24.py verbatim + the mixed-logit predictive noise (SIG, NZ; SIG=0 reproduces it exactly).
box1 R167 copy (MODE va|d6, NRUN runs, per-run p saved) of box3_r99_f24.py. R99 (box3): F24 variants = Nihal's user posterior-predictive column (loop-feinmaster docs/LOOP_feinmaster/diag/fm_d7_bayes.py,
estimator copied verbatim: exact 11-way MNL z = B u.v + outside option c, warm-up clicks as B u.Sw, vMF importance sampling around
a centre mu with Laplace kappa x KS, predictive p_i = E_w[softmax_i(u)]), with B, U, V as parameters and no gate (box2 runs the
honest offset test). Output = std(log mean_runs p) over the pool val rows (= fm_f24_gate.py's zc_logmean, i.e. fm_f24_va.npy's form),
pool va_rowidx order.
  (a) joint-MAP beta B:  UFILE/VFILE = <FM_ROOT>/data/fm_b2_joint_b<B>_{U,V}.npy (box/r99_fm_a2_joint.py B 2 va)
  (b) V fixed at R25:    VFILE = R25 K24 vectors at C4 (unit), UFILE = rocchio (unit mean of V over the user's clicks < C4 + warm-ups)
Leak-free as the original: events e_ts < C4 (labels + slates), warm-up clicks h_ts < T0; val rows only scored.
  B=20 UFILE=... VFILE=... TAG=b20 python box/box3_r99_f24.py   -> box/work/r99/f24_<TAG>_va.npy
"""
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score as AUC

t00 = time.time(); say = lambda *x: print(f"[{time.time() - t00:5.0f}s]", *x, flush=True)
torch.set_num_threads(int(os.environ.get("NT", 10)))
T0, DAY = 1737331200, 86400; MODE = os.environ.get("MODE", "va"); C4 = T0 + {"d6": 6, "c3": 3}.get(MODE, 4) * DAY; NU, NI = 54456, 50000; d = 8   # box1 R167: MODE d6 = cut C6
B = float(os.environ.get("B", 14)); c = float(os.environ.get("C", 3.5)); TAG = os.environ["TAG"]
SIG = float(os.environ.get("SIG", 0.0)); NZ = int(os.environ.get("NZ", 4)); zrng = np.random.default_rng(777)
CFG = [(96, 0.7, 0), (96, 0.5, 2), (192, 0.7, 1)]; NRUN = int(os.environ.get("NRUN", 16))
RUNS = (CFG + [(CFG[(s - 3) % 3][0], CFG[(s - 3) % 3][1], s) for s in range(3, 16)])[:NRUN]   # box1 R167: shipped 3 + 13 cycling the same configs at seeds 3..15
T = np.load("data/train.npz"); T = {k: T[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
_cutkey = {"c3": "_cut1737590400", "d6": "_cut1737849600"}.get(MODE)   # mia 10:44: a C3 / d6 column must not read the C4 joint
if _cutkey: assert _cutkey in os.environ["VFILE"] and _cutkey in os.environ.get("UFILE", ""), f"MODE {MODE}: UFILE / VFILE must be the {_cutkey} joint"
V = torch.from_numpy(np.load(os.environ["VFILE"]).astype(np.float32))
o = np.argsort(T["r_ev"], kind="stable")
cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
pe = np.flatnonzero(T["e_ts"] < C4)
eu_all = T["e_user"][pe].astype(np.int64)
so = np.argsort(eu_all, kind="stable"); pe = pe[so]; eu_all = eu_all[so]
Ce = torch.from_numpy(cand[pe].astype(np.int64)); Ye = torch.from_numpy(yev[pe].astype(np.float32))
eoff = np.searchsorted(eu_all, np.arange(NU + 1))
hu = np.repeat(T["e_user"].astype(np.int64), np.diff(T["h_off"])); m = T["h_ts"] < T0
k = np.unique((hu[m] * NI + T["h_item"][m]) * (1 << 22) + (T["h_ts"][m] - T0 + 30 * DAY) // 60)
wu = torch.from_numpy(k // (NI * (1 << 22))); wi = torch.from_numpy((k // (1 << 22)) % NI)
Sw = torch.zeros(NU, 8).index_add_(0, wu, V[wi])
say(f"{TAG}: B {B}, c {c}, events < C4 {len(pe)}, warm-up clicks {len(k)}")
if os.environ.get("UFILE", "rocchio") == "rocchio":
    clk = torch.zeros(NU, 8).index_add_(0, torch.from_numpy(eu_all), (Ye[:, :, None] * V[Ce]).sum(1)) + Sw
    U = clk.numpy()
else:
    U = np.load(os.environ["UFILE"])
Un = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9); nod = np.linalg.norm(U, axis=1) < 1e-6
P0 = np.load("adx/pool_rg/pool_r6_rg.npz"); ri = P0["va_rowidx"] if MODE == "va" else np.load({"c3": "box/work/r170/box3_c3_rows.npy"}.get(MODE, "box/work/bu08/magpie_d6_rows.npy")).astype(np.int64); y = P0["y_va"] if MODE == "va" else T["r_click"][ri]
if MODE in ("d6", "c3"): assert (T["e_ts"][T["r_ev"][ri]] >= C4).all()
tu = T["r_user"][ri].astype(np.int64); ti = T["r_item"][ri].astype(np.int64)
eu_v = tu[::10]; Vv = V[torch.from_numpy(ti.reshape(-1, 10))]; Ev = len(eu_v)
eu_t = torch.from_numpy(eu_all)
preds = []
for K, KS, SEED in RUNS:
    rng = np.random.default_rng(SEED)
    mu_np = Un.copy(); mu_np[nod] = rng.standard_normal((nod.sum(), 8)); mu_np /= np.linalg.norm(mu_np, axis=1, keepdims=True)
    mu = torch.from_numpy(mu_np.astype(np.float32))
    z = B * torch.einsum("ed,ekd->ek", mu[eu_t], V[Ce])
    lse = torch.logsumexp(torch.cat([z, torch.full((len(z), 1), c)], 1), 1)
    p = torch.exp(z - lse[:, None]); Vc = V[Ce]
    g = B * torch.zeros(NU, 8).index_add_(0, eu_t, ((Ye - p)[:, :, None] * Vc).sum(1)) + B * Sw
    mvec = (p[:, :, None] * Vc).sum(1)
    trH = B ** 2 * torch.zeros(NU).index_add_(0, eu_t, (p * (Vc ** 2).sum(2)).sum(1) - (mvec ** 2).sum(1))
    kap = np.clip(((g * mu).sum(1) + trH * (7 / 8) / 7).numpy(), 0.5, None) * KS
    del z, lse, p, Vc, mvec

    def vmf(mu_b, kap_b, n):
        mm = len(kap_b); kk = np.repeat(kap_b, n)
        bq = (-2 * kk + np.sqrt(4 * kk ** 2 + (d - 1) ** 2)) / (d - 1)
        x0 = (1 - bq) / (1 + bq); c0 = kk * x0 + (d - 1) * np.log(1 - x0 ** 2)
        w = np.empty(len(kk)); todo = np.arange(len(kk))
        while len(todo):
            zb = rng.beta((d - 1) / 2, (d - 1) / 2, len(todo))
            ww = (1 - (1 + bq[todo]) * zb) / (1 - (1 - bq[todo]) * zb)
            acc = kk[todo] * ww + (d - 1) * np.log(1 - x0[todo] * ww) - c0[todo] >= np.log(rng.random(len(todo)))
            w[todo[acc]] = ww[acc]; todo = todo[~acc]
        M = np.repeat(mu_b, n, 0)
        v = rng.standard_normal((len(kk), d)); v -= (v * M).sum(1, keepdims=True) * M; v /= np.linalg.norm(v, axis=1, keepdims=True)
        s = w[:, None] * M + np.sqrt(np.clip(1 - w ** 2, 0, None))[:, None] * v
        return s.reshape(mm, n, d).astype(np.float32)

    Us = np.zeros((NU, K, 8), np.float32); Wl = np.zeros((NU, K), np.float32); ess = np.zeros(NU)
    for a in range(0, NU, 3000):
        b_ = min(NU, a + 3000)
        S = torch.from_numpy(vmf(mu_np[a:b_], kap[a:b_], K)); e0, e1 = eoff[a], eoff[b_]
        lu = torch.from_numpy(eu_all[e0:e1] - a)
        zz = B * torch.einsum("ekd,eid->eki", S[lu], V[Ce[e0:e1]])
        l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
        lle = (Ye[e0:e1][:, None, :] * zz).sum(2) - l
        ll = torch.zeros(b_ - a, K).index_add_(0, lu, lle) + B * torch.einsum("nkd,nd->nk", S, Sw[a:b_])
        lq = torch.from_numpy(kap[a:b_].astype(np.float32))[:, None] * torch.einsum("nkd,nd->nk", S, mu[a:b_])
        lw = ll - lq; lw = lw - lw.max(1, keepdim=True).values; w = torch.exp(lw); w = w / w.sum(1, keepdim=True)
        Us[a:b_] = S.numpy(); Wl[a:b_] = w.numpy(); ess[a:b_] = (1 / (w ** 2).sum(1)).numpy()
    pred = np.zeros((Ev, 10))
    for a in range(0, Ev, 4000):
        b_ = min(Ev, a + 4000); uu = eu_v[a:b_]
        S = torch.from_numpy(Us[uu]); w = torch.from_numpy(Wl[uu])
        acc = torch.zeros(b_ - a, 10)   # fable-A f24n: mixed-logit predictive, per-event taste noise on each posterior sample
        for _ in range(NZ if SIG > 0 else 1):
            Sn = S + SIG * torch.from_numpy(zrng.standard_normal(S.shape).astype(np.float32)) if SIG > 0 else S
            Sn = Sn / (Sn.norm(dim=2, keepdim=True) + 1e-9)
            zz = B * torch.einsum("nkd,nid->nki", Sn, Vv[a:b_])
            l = torch.logsumexp(torch.cat([zz, torch.full(zz.shape[:2] + (1,), c)], 2), 2)
            acc += (w[:, :, None] * torch.exp(zz - l[:, :, None])).sum(1)
        pred[a:b_] = (acc / (NZ if SIG > 0 else 1)).numpy()
    preds.append(pred.ravel()); del Us, Wl
    os.makedirs("box/work/r170/f24/runs", exist_ok=True); np.save(f"box/work/r170/f24/runs/f24_{MODE}_K{K}_ks{KS}_s{SEED}_p.npy", pred.ravel().astype(np.float32))
    say(f"run K{K} ks{KS} s{SEED}: ESS median {np.median(ess):.1f}; pred AUC {AUC(y, pred.ravel()):.5f}")
P = np.mean(preds, 0); z = np.log(P + 1e-12); z = (z - z.mean()) / (z.std() + 1e-12)
np.save(f"box/work/r170/f24/f24_{TAG}_{MODE}.npy", z.astype(np.float32))
say(f"DONE {TAG}: column AUC {AUC(y, z):.5f} -> box/work/r99/f24_{TAG}_va.npy (pool va_rowidx order)")
