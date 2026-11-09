#!/usr/bin/env python3
"""Twin ceiling (issue #23, docs/PROBE_TRANSFORMER.md section 7): the best AUC possible if our model were the generator.

For one beta: build a world that follows our model exactly (unit users and items on the 8-sphere, MNL over the 10 real
candidates, repeat bonus for the last 20 clicks, per-user no-click utility c_u ~ N(c0, sigma^2)), refit c0 and gamma so
the world matches the real no-click rate and the real repeat-candidate CTR, replay the real timeline (warm-up clicks,
train events, eval events) and score the eval events with the TRUE probabilities. That AUC is the Bayes ceiling on the
same scale as the public board. Also reports the ceiling on the VAL_DAY=4 split (each user's first event in days 4-7),
where our pipeline is scored, so the margin (ceiling - pipeline) can be measured by run_twin_overnight.sh.

Differences from twin.py: truth item vectors come from the day-4 fine-tuned file (no final-cutoff file exists),
c0 and gamma are calibrated per beta instead of passed in, and the ceilings are computed here.

  python twin_ceiling.py 6.0            # writes data/twin_b6.0/{train,eval,meta,truth}.npz and ceiling.json
  SIGMA=0.6 SEED=42 python twin_ceiling.py 4.7
"""
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

F32 = np.float32
DAY, T0 = 86400, 1737331200
CUT = T0 + 7 * DAY
VAL_C = T0 + 4 * DAY
beta = float(sys.argv[1])
sigma = float(os.environ.get("SIGMA", 0.6))
OUT = os.environ.get("OUT", f"data/twin_b{beta:g}")
rng = np.random.default_rng(int(os.environ.get("SEED", 42)))
os.makedirs(OUT, exist_ok=True)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
meta = np.load("data/meta.npz"); NU, NI = int(meta["n_users"]), int(meta["n_items"])
nT = len(T["e_ts"])
rowsT = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)           # rows of each train event
rowsE = np.argsort(E["r_ev"], kind="stable").reshape(-1, 10)
CT = T["r_item"][rowsT]; CE_ = E["r_item"][rowsE]                         # candidates per event

# ---------------------------------------------------------------- truth vectors (as twin.py, day-4 item vectors)
z = np.load("data/ft_c1737676800_k14_r0.4_c0.35_e8.npz"); Vf = z["V"]
Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
V = Vc @ W.T; V = (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(F32)
hu = np.concatenate([T["e_user"][np.repeat(np.arange(nT), np.diff(T["h_off"]))],
                     E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]])
hi = np.concatenate([T["h_item"], E["h_item"]]); hts = np.concatenate([T["h_ts"], E["h_ts"]])
key = np.unique((hu.astype(np.int64) * NI + hi) * 2**21 + (hts - hts.min()) // 60)  # deduplicated real click log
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
# c_u = c0 + sigma * zu. zu is N(0,1) but assigned by rank of the user's REAL has-click rate (shrunk to the mean with
# 5 pseudo-events; users with no train event get the mean, ties broken at random), so a user who rarely clicks in
# reality also rarely clicks in the twin, as U is each user's real taste direction.
_n = np.bincount(T["e_user"], minlength=NU); _k = np.bincount(T["r_user"], weights=T["r_click"], minlength=NU)
_rate = (_k + 5 * (_k.sum() / max(_n.sum(), 1))) / (_n + 5)
_rank = np.lexsort((rng.random(NU), -_rate)).argsort()            # high click rate -> low no-click utility
zu = norm.ppf((_rank + 0.5) / NU).astype(F32)
log(f"truth built: {NU:,} users, {NI:,} items, beta {beta}, sigma {sigma}")

# ---------------------------------------------------------------- calibration targets from the real data
COS_T = np.einsum("ed,ekd->ek", U[T["e_user"]], V[CT])                  # true cosines, train events
hk = np.unique(np.repeat(np.arange(nT), np.diff(T["h_off"])).astype(np.int64) * NI + T["h_item"])
REP_real = np.isin(np.arange(nT, dtype=np.int64)[:, None] * NI + CT, hk)
Y_real = T["r_click"][rowsT]
tgt_has = Y_real.max(1).mean(); tgt_rep = Y_real[REP_real].mean()
log(f"real targets: has-click {tgt_has:.4f}, repeat-candidate CTR {tgt_rep:.4f} ({REP_real.mean():.4f} of rows)")


def expected(c0, g, cos, rep):
    Z = beta * cos + g * rep
    mx = np.maximum(Z.max(1), c0 + sigma * zu[T["e_user"]])
    ez = np.exp(Z - mx[:, None]); den = ez.sum(1) + np.exp(c0 + sigma * zu[T["e_user"]] - mx)
    p = ez / den[:, None]
    return p.sum(1).mean(), p[rep].mean()


def calibrate(cos, rep, x0):
    f = lambda x: np.array(expected(x[0], x[1], cos, rep)) - [tgt_has, tgt_rep]
    return least_squares(f, x0, x_scale=[1.0, 1.0]).x


# ---------------------------------------------------------------- replay the timeline
def simulate(c0, g):
    cu = (c0 + sigma * zu).astype(F32)
    hist = [[] for _ in range(NU)]; hist_t = [[] for _ in range(NU)]
    exp_cnt = np.bincount(T["r_item"], minlength=NI).astype(float); pop = exp_cnt / exp_cnt.sum()
    wm = L_ts < T0; wu, wts = L_u[wm], L_ts[wm]
    o = np.lexsort((wts, wu)); wu, wts = wu[o], wts[o]
    cand_w = rng.choice(NI, size=(len(wu), 10), p=pop)
    uw = rng.random(len(wu))
    for k in range(len(wu)):                                             # warm-up: forced choice, as twin.py
        u = wu[k]; c = cand_w[k]; h = hist[u][-20:]
        zz = beta * (V[c] @ U[u]) + g * np.fromiter((x in h for x in c), bool, 10)
        p = np.exp(zz - zz.max()); cs = np.cumsum(p / p.sum())
        hist[u].append(int(c[min(int(np.searchsorted(cs, uw[k])), 9)])); hist_t[u].append(int(wts[k]))

    def run(D, C, rows):
        """Replay D's events in time order. The real slate generator re-shows past clicks (2.6% of real candidates
        are in the user's history). To keep that in the twin, a candidate that was the user's r-th most recent REAL
        click is replaced by the twin user's r-th most recent click (skipped if that would duplicate a candidate)."""
        n = len(D["e_ts"]); order = np.argsort(D["e_ts"], kind="stable"); Cn = C.copy(); hoff = D["h_off"]
        y = np.zeros(len(D["r_ev"]), np.int8); pt = np.zeros(len(D["r_ev"]), F32); rep = np.zeros((n, 10), bool)
        Hi, Ht, Hl = [None] * n, [None] * n, np.zeros(n, np.int64)
        ur = rng.random(n)
        for e in order:
            u = D["e_user"][e]; c = Cn[e]; last = hist[u][-20:]
            rh = D["h_item"][hoff[e]:hoff[e + 1]]
            if len(rh):
                pos = dict(zip(rh.tolist(), range(len(rh))))                 # real item -> index of its last occurrence
                for j in range(10):
                    i = pos.get(int(c[j]))
                    if i is not None:
                        r_ = len(rh) - i                                     # 1 = most recent real click
                        if r_ <= len(last) and last[-r_] not in c:
                            c[j] = last[-r_]
            Hi[e] = last; Ht[e] = hist_t[u][-20:]; Hl[e] = len(last)
            r = np.fromiter((x in last for x in c), bool, 10); rep[e] = r
            zz = beta * (V[c] @ U[u]) + g * r
            mx = max(zz.max(), cu[u]); ez = np.exp(zz - mx); p = ez / (ez.sum() + np.exp(cu[u] - mx))
            pt[rows[e]] = p
            cs = np.cumsum(p)
            if ur[e] < cs[-1]:
                k = int(np.searchsorted(cs, ur[e])); y[rows[e][k]] = 1
                hist[u].append(int(c[k])); hist_t[u].append(int(D["e_ts"][e]))
        off = np.zeros(n + 1, np.int64); np.cumsum(Hl, out=off[1:])
        h_item = np.fromiter((x for lst in Hi for x in lst), np.int32, off[-1])
        h_ts = np.fromiter((x for lst in Ht for x in lst), np.int64, off[-1])
        return y, pt, off, h_item, h_ts, rep, Cn

    sT = run(T, CT, rowsT); sE = run(E, CE_, rowsE)
    return cu, sT, sE


x = calibrate(COS_T, REP_real, np.array([2.8, 0.3]))
log(f"calibrated on real histories: c0 {x[0]:.3f}, gamma {x[1]:.3f}")
for it in range(3):                                                      # twin histories differ: re-calibrate on them
    xs = x.copy(); cu, sT, sE = simulate(*xs)
    yT, pT, offT, hiT, htT, repT, CTn = sT
    Yt = yT[rowsT]; has_tw = Yt.max(1).mean(); rep_tw = Yt[repT].mean()
    log(f"  sim {it}: has-click {has_tw:.4f} (real {tgt_has:.4f}), repeat CTR {rep_tw:.4f} (real {tgt_rep:.4f}), "
        f"repeat rows {repT.mean():.4f} (real {REP_real.mean():.4f})")
    if abs(has_tw - tgt_has) < 0.004 and abs(rep_tw - tgt_rep) < 0.01:
        break
    x = calibrate(np.einsum("ed,ekd->ek", U[T["e_user"]], V[CTn]), repT, x)
    log(f"  re-calibrated on twin histories: c0 {x[0]:.3f}, gamma {x[1]:.3f}")
yE, pE, offE, hiE, htE, repE, CEn = sE
x = xs                                                                   # parameters of the simulation actually kept

# ---------------------------------------------------------------- save the twin for the pipeline (DATA_DIR=OUT)
riT = T["r_item"].copy(); riT[rowsT] = CTn; riE = E["r_item"].copy(); riE[rowsE] = CEn
log(f"candidates swapped to keep re-shown clicks: train {(riT != T['r_item']).mean():.4f}, "
    f"eval {(riE != E['r_item']).mean():.4f} of rows")
Tn = dict(T); Tn.update(r_click=yT, r_item=riT, h_off=offT, h_item=hiT, h_ts=htT)
En = dict(E); En.update(r_item=riE, h_off=offE, h_item=hiE, h_ts=htE)
np.savez(f"{OUT}/train.npz", **Tn); np.savez(f"{OUT}/eval.npz", **En)
np.savez(f"{OUT}/meta.npz", n_users=NU, n_items=NI)
np.savez(f"{OUT}/truth.npz", U=U, V=V, cu=cu, p_train=pT, p_eval=pE, y_eval=yE,
         params=np.array([beta, x[1], x[0], sigma]))
log(f"saved twin to {OUT}/")


# ---------------------------------------------------------------- ceilings
def mc_auc(P, n=40):
    """Expected AUC of the true probabilities P (events x 10) over fresh label draws; labels from the same P."""
    out = []
    for _ in range(n):
        cs = np.cumsum(P, 1); r = rng.random(len(P))[:, None]
        k = (cs < r).sum(1); Y = np.zeros_like(P, dtype=np.int8)
        hit = k < 10; Y[np.flatnonzero(hit), k[hit]] = 1
        out.append(roc_auc_score(Y.ravel(), P.ravel()))
    return float(np.mean(out)), float(np.std(out) / np.sqrt(n))


def parts(P, Y):
    has = Y.max(1) == 1
    S = P[has]; sc = S[Y[has] == 1][:, None]
    within = float(((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18)
    return dict(global_auc=float(roc_auc_score(Y.ravel(), P.ravel())), within=within,
                has_click_auc=float(roc_auc_score(has, P.sum(1))))


PE = pE[rowsE]; YE = yE[rowsE]
mv = np.where((T["e_ts"] >= VAL_C) & (T["e_ts"] < CUT))[0]                # pipeline.first_events(VAL_C, CUT)
_, f = np.unique(T["e_user"][mv], return_index=True); va = mv[f]
PV = pT[rowsT[va]]; YV = yT[rowsT[va]]
res = dict(beta=beta, gamma=float(x[1]), c0=float(x[0]), sigma=sigma,
           twin_has_click=float(has_tw), twin_repeat_ctr=float(rep_tw),
           real_has_click=float(tgt_has), real_repeat_ctr=float(tgt_rep),
           eval_ceiling_expected=mc_auc(PE), eval_realized=parts(PE, YE),
           val4_ceiling_expected=mc_auc(PV), val4_realized=parts(PV, YV), val4_events=int(len(va)))
# twin-vs-real check: has-click by history length (real: data, twin: simulated histories)
hlT = np.diff(offT); hlR = np.diff(T["h_off"])
res["has_by_histlen"] = {f"{a}-{b}": [float(Y_real.max(1)[(hlR >= a) & (hlR <= b)].mean()),
                                      float(Yt.max(1)[(hlT >= a) & (hlT <= b)].mean())]
                         for a, b in ((0, 0), (1, 5), (6, 19), (20, 20))}



def excess_var(has):
    """Between-user variance of has-click rates beyond binomial noise (users with >= 10 train events)."""
    eu = T["e_user"]; n = np.bincount(eu, minlength=NU); k = np.bincount(eu, weights=has, minlength=NU)
    ok = n >= 10; r = k[ok] / n[ok]
    return float(r.var() - np.mean(r * (1 - r) / (n[ok] - 1)))


res["user_has_excess_var"] = [excess_var(Y_real.max(1).astype(float)), excess_var(Yt.max(1).astype(float))]
with open(f"{OUT}/ceiling.json", "w") as fh:
    json.dump(res, fh, indent=1)
log(json.dumps(res, indent=1))
