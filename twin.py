#!/usr/bin/env python3
"""Synthetic twin: re-simulate every click on the REAL slates and timeline from an explicit generator,
so the Bayes-optimal AUC is known and our pipeline can be run against ground truth.

Generator (reconstructed from the data and the research report):
  u_user, v_item  = unit vectors in 8 dims (our best estimates are used as the truth)
  utility(j)      = beta * u.v_j + gamma * 1[j in user's last 20 clicks]
  no-click        = c0 + sigma * z_user,   z_user ~ N(0, 1)
  P(j) = exp(utility_j) / (exp(no-click) + sum_k exp(utility_k))

  python twin.py <beta> <gamma> <c0> <sigma> [out_dir]     -> writes out_dir/{train,eval,meta,truth}.npz
"""
import os
import sys
import time

import numpy as np

F32 = np.float32
DAY, T0, CUT = 86400, 1737331200, 1737331200 + 7 * 86400
beta, gamma, c0, sigma = (float(x) for x in sys.argv[1:5])
OUT = sys.argv[5] if len(sys.argv) > 5 else "data_twin"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)
t0 = time.time()

T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
meta = np.load("data/meta.npz"); NU, NI = int(meta["n_users"]), int(meta["n_items"])

# ---- truth: item vectors = 8-dim sphere projection of the final fine-tuned vectors; users = their Rocchio direction
z = np.load(f"data/ft_c{CUT}_k14_r0.4_c0.35_e8.npz"); Vf = z["V"]
Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
V = Vc @ W.T; V = (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(F32)
hu = np.concatenate([T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))],
                     E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]])
hi = np.concatenate([T["h_item"], E["h_item"]]); hts = np.concatenate([T["h_ts"], E["h_ts"]])
key = np.unique((hu.astype(np.int64) * NI + hi) * 2**21 + (hts - hts.min()) // 60)  # dedupe the real click log
L_u = ((key // 2**21) // NI).astype(np.int32); L_i = ((key // 2**21) % NI).astype(np.int32)
L_ts = (key % 2**21) * 60 + hts.min()
Qa = np.zeros((NU, 8), F32); np.add.at(Qa, L_u, V[L_i])
m = T["r_click"] == 0
Qb = np.zeros((NU, 8), F32); np.add.at(Qb, T["r_user"][m], V[T["r_item"][m]])
nc = np.bincount(L_u, minlength=NU)[:, None]; ns = np.bincount(T["r_user"][m], minlength=NU)[:, None]
U = Qa / np.maximum(nc, 1) - 0.8 * (ns / (ns + 50)) * Qb / np.maximum(ns, 1)
nrm = np.linalg.norm(U, axis=1, keepdims=True)
rand = rng.standard_normal((NU, 8)).astype(F32); rand /= np.linalg.norm(rand, axis=1, keepdims=True)
U = np.where(nrm > 1e-6, U / np.maximum(nrm, 1e-9), rand).astype(F32)
cu = (c0 + sigma * rng.standard_normal(NU)).astype(F32)
print(f"[{time.time()-t0:4.0f}s] truth built: {NU:,} users, {NI:,} items", flush=True)

# ---- warm-up: each user's real warm-up click times; each click = forced choice among 10 popularity-sampled items
exp_cnt = np.bincount(T["r_item"], minlength=NI).astype(float); pop = exp_cnt / exp_cnt.sum()
wm = L_ts < T0
wu, wts = L_u[wm], L_ts[wm]
o = np.lexsort((wts, wu)); wu, wts = wu[o], wts[o]
hist = [[] for _ in range(NU)]; hist_t = [[] for _ in range(NU)]
cand_w = rng.choice(NI, size=(len(wu), 10), p=pop)
for k in range(len(wu)):
    u = wu[k]; c = cand_w[k]; h = hist[u]
    zz = beta * (V[c] @ U[u]) + gamma * np.fromiter((x in h[-20:] for x in c), bool, 10)
    p = np.exp(zz - zz.max()); p /= p.sum()
    j = c[rng.choice(10, p=p)]
    h.append(int(j)); hist_t[u].append(int(wts[k]))
print(f"[{time.time()-t0:4.0f}s] warm-up simulated: {len(wu):,} clicks", flush=True)


def run(D, store_truth):
    """Replay events of D in time order; returns new click labels, true probs, and CSR histories."""
    n_ev = len(D["e_ts"]); order = np.argsort(D["e_ts"], kind="stable")
    rows_by_ev = np.argsort(D["r_ev"], kind="stable").reshape(-1, 10)
    y = np.zeros(len(D["r_ev"]), np.int8); ptrue = np.zeros(len(D["r_ev"]), F32)
    H_items, H_ts, H_len = [None] * n_ev, [None] * n_ev, np.zeros(n_ev, np.int64)
    for e in order:
        u = D["e_user"][e]; rw = rows_by_ev[e]; c = D["r_item"][rw]; h = hist[u]
        last = h[-20:]
        H_items[e] = last; H_ts[e] = hist_t[u][-20:]; H_len[e] = len(last)
        zz = beta * (V[c] @ U[u]) + gamma * np.fromiter((x in last for x in c), bool, 10)
        mx = max(zz.max(), cu[u]); ez = np.exp(zz - mx); den = ez.sum() + np.exp(cu[u] - mx)
        p = ez / den; ptrue[rw] = p
        r = rng.random()
        cs = np.cumsum(p)
        if r < cs[-1]:
            k = int(np.searchsorted(cs, r)); y[rw[k]] = 1
            h.append(int(c[k])); hist_t[u].append(int(D["e_ts"][e]))
    off = np.zeros(n_ev + 1, np.int64); np.cumsum(H_len, out=off[1:])
    h_item = np.fromiter((x for lst in H_items for x in lst), np.int32, off[-1])
    h_ts = np.fromiter((x for lst in H_ts for x in lst), np.int64, off[-1])
    return y, ptrue, off, h_item, h_ts


yT, pT, offT, hiT, htT = run(T, True)
print(f"[{time.time()-t0:4.0f}s] train replayed: CTR {yT.mean():.4f}, events with click "
      f"{np.bincount(T['r_ev'], weights=yT).astype(bool).mean():.3f}", flush=True)
yE, pE, offE, hiE, htE = run(E, True)
Tn = dict(T); Tn.update(r_click=yT, h_off=offT, h_item=hiT, h_ts=htT)
En = dict(E); En.update(h_off=offE, h_item=hiE, h_ts=htE)
np.savez(f"{OUT}/train.npz", **Tn); np.savez(f"{OUT}/eval.npz", **En)
np.savez(f"{OUT}/meta.npz", n_users=NU, n_items=NI)
np.savez(f"{OUT}/truth.npz", U=U, V=V, cu=cu, p_train=pT, p_eval=pE, y_eval=yE,
         params=np.array([beta, gamma, c0, sigma]))
# quick calibration statistics vs the real data
rep = np.zeros(len(T["r_ev"]), bool)
ev_rows = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
for e in range(len(T["e_ts"])):
    s = set(hiT[offT[e]:offT[e + 1]].tolist()); rw = ev_rows[e]
    rep[rw] = [x in s for x in T["r_item"][rw]]
print(f"[{time.time()-t0:4.0f}s] repeat-candidate CTR twin {yT[rep].mean():.3f} (real ~0.30); "
      f"no-click events twin {1 - np.bincount(T['r_ev'], weights=yT).astype(bool).mean():.3f} (real 0.371)", flush=True)
print(f"saved twin to {OUT}/", flush=True)
