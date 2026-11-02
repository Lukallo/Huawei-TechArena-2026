#!/usr/bin/env python3
"""F5 REAL (loop-feinmaster): fm_f5_k4sph.py with lsphfit.py's actual 8-sphere vectors (data/sphfit_c{C4}_k24_lw.npy,
B6 recipe: build_ft.py 4 + lsphfit.py with K_SVD=24 FT_LOGW=0.3 FT_EPOCHS=16) in place of the SVD proxy; vMF beta kept
positive (exp). Adds the F1-style event-half cross-fit. Writes data/fm_f5r_va.npy. Below: the proxy docstring.

F5 (loop-feinmaster): cohort-matched sphere scoring for k = h_len in 1..4, NUMPY PROXY.

Deviation from the QUEUE spec: lsphfit.py needs torch (not installed here) and the pipeline fine-tune cache
(data/ft_c*.npz, absent in this fresh container), so the sphere vectors are a proxy: unit 8-sphere item vectors from
the pre-C4 click matrix (train clicks with event time < C4 plus warm-up history clicks h_ts < T0, binary, row/col ^0.5
normalised, svds k = 9, factor 0 dropped). The vectors are FIXED; what is tested is the F5 mechanism itself: per-k
parameters (and the vMF joint-uncertainty form, joint_vmf.log_joint) fitted on cohort-matched pre-C4 events vs the same
form fitted on the whole population.

Models (11-way softmax over 10 candidates + no-click, as lsphfit.py):
  rocchio: U_j = beta * q.v_j + gamma * rep_j, U_0 = c0, q = mean(history clicks) - alpha * ns/(ns+50) * mean(prior skips)
  vmf:     U_j = log_joint(beta, kappa1 * k, kv0 * (1 + n_clicks_j)^0.5, mu_q . v_j) + gamma * rep_j, mu_q = q / |q|
Fits: "pop" on a 120k sample of all pre-C4 events with h_len >= 1, "perk" on pre-C4 events with h_len = k (each k).
Prior skips of a training event = non-clicked items of the user's EARLIER train events (all < C4).
Val h 1-4 pool rows: history = the event's own history (entirely pre-C4, asserted), skips = all pre-C4 train events.
Gate: probit(rank(blend)) + g * z, z = within-event-centred score on h 1-4 rows (0 elsewhere), g on 3 user folds,
held-out on the 4th (4 rotations), global delta; also restricted to u_imp = 0 and u_imp 1-20 rows; noise control.
Writes data/fm_f5_va.npy (OOF of the best variant), RVA data/fm_pool_rva.npy. < 2 GB.
"""
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.metrics import roc_auc_score as AUC
from joint_vmf import log_joint
from fm_cohorts import load_pool, val_cohorts, within_auc, cohort_table, T0, DAY

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)
C4 = T0 + 4 * DAY; NU, NI, D = 54456, 50000, 8
_z = np.load("data/train.npz"); T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
y, ri, blend, rg = load_pool(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri)
NE = len(T["e_ts"]); ets = T["e_ts"]; eu = T["e_user"].astype(np.int64); hl_e = np.diff(T["h_off"])
o = np.argsort(T["r_ev"], kind="stable"); assert (np.diff(T["r_ev"][o].reshape(-1, 10), axis=1) == 0).all()
cand = T["r_item"][o].reshape(-1, 10).astype(np.int64); yev = T["r_click"][o].reshape(-1, 10).astype(np.int8)
pre = ets < C4

# ---- item vectors: lsphfit.py output for C4 (pre-C4 events + slate-less clicks only)
V = np.load(f"data/sphfit_c{C4}_k24_lw.npy").astype(np.float64); assert V.shape == (NI, D)
rpre = pre[T["r_ev"]] & (T["r_click"] == 1)
hev = np.repeat(np.arange(NE), hl_e); hwarm = T["h_ts"] < T0
cu = np.r_[T["r_user"][rpre].astype(np.int64), eu[hev[hwarm]]]; ci = np.r_[T["r_item"][rpre].astype(np.int64), T["h_item"][hwarm].astype(np.int64)]
key = np.unique(cu * NI + ci); nclk = np.bincount(key % NI, minlength=NI).astype(float)   # unique-user clicks per item < C4
say(f"lsphfit vectors loaded {V.shape}, norms {np.linalg.norm(V, axis=1).mean():.3f}")

# ---- per-event user vectors: history click mean, prior skip mean
def hist_mean(evs):
    ln = hl_e[evs]; idx = np.concatenate([np.arange(T["h_off"][e], T["h_off"][e + 1]) for e in evs])
    grp = np.repeat(np.arange(len(evs)), ln)
    Q = np.zeros((len(evs), D)); np.add.at(Q, grp, V[T["h_item"][idx]])
    hi = np.full((len(evs), 20), -1); pos = np.arange(len(idx)) - np.repeat(np.cumsum(ln) - ln, ln)
    hi[grp, pos] = T["h_item"][idx]
    return Q / np.maximum(ln, 1)[:, None], hi, idx


skv = ((1 - yev)[:, :, None] * V[cand]).sum(1); skn = (1 - yev).sum(1).astype(float)   # per event
oe = np.lexsort((ets, eu)); first = np.r_[True, eu[oe][1:] != eu[oe][:-1]]
cs = np.cumsum(skv[oe], 0); cn = np.cumsum(skn[oe])
gstart = np.maximum.accumulate(np.where(first, np.arange(NE), 0))
base_s = cs[np.maximum(gstart - 1, 0)] * (gstart > 0)[:, None]                # cumulative of earlier users
base_n = cn[np.maximum(gstart - 1, 0)] * (gstart > 0)
prior_s = np.zeros((NE, D)); prior_n = np.zeros(NE)
prior_s[oe] = cs - skv[oe] - base_s; prior_n[oe] = cn - skn[oe] - base_n          # earlier events of the user only
assert np.all(prior_n >= -1e-6)
# for val: all pre-C4 events of the user
us = np.zeros((NU, D)); un = np.zeros(NU); pe = np.flatnonzero(pre)
np.add.at(us, eu[pe], skv[pe]); np.add.at(un, eu[pe], skn[pe])
say("skip sums done")


def event_data(evs, val=False):
    Q, hi, idx = hist_mean(evs)
    if val:
        assert (T["h_ts"][idx] < C4).all()
        S, ns = us[eu[evs]], un[eu[evs]]
    else:
        S, ns = prior_s[evs], prior_n[evs]
    C = cand[evs]; rep = (hi[:, None, :] == C[:, :, None]).any(2).astype(float)
    return dict(Q=Q, S=S / np.maximum(ns, 1)[:, None], w=(ns / (ns + 50))[:, None], C=C, rep=rep, k=hl_e[evs].astype(float),
                kv=np.sqrt(1 + nclk[C]))


def util(p, d, form):
    q = d["Q"] - p["alpha"] * d["w"] * d["S"]
    if form == "rocchio":
        U = p["beta"] * np.einsum("bd,bkd->bk", q, V[d["C"]])
    else:
        mu = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9); t = np.einsum("bd,bkd->bk", mu, V[d["C"]])
        ku = np.repeat((np.exp(p["lk1"]) * d["k"])[:, None], 10, 1); kv = np.exp(p["lkv"]) * d["kv"]
        U = log_joint(np.exp(p["lb"]), ku, kv, np.clip(t, -1, 1), n_terms=25)
    return U + p["gamma"] * d["rep"]


NAMES = {"rocchio": ["beta", "alpha", "gamma", "c0"], "vmf": ["lb", "alpha", "gamma", "c0", "lk1", "lkv"]}
X0 = {"rocchio": [4.0, 0.8, 0.3, 1.0], "vmf": [np.log(4.0), 0.8, 0.3, 1.0, np.log(3.0), np.log(5.0)]}


def nll(x, d, cp, form):
    p = dict(zip(NAMES[form], x)); U = util(p, d, form)
    Z = np.c_[U, np.full(len(U), p["c0"])]
    return float(-(Z[np.arange(len(Z)), cp] - logsumexp(Z, 1)).mean())


def fit(evs, form):
    d = event_data(evs); hc = yev[evs].max(1) > 0; cp = np.where(hc, yev[evs].argmax(1), 10)
    r = minimize(nll, X0[form], args=(d, cp, form), method="Nelder-Mead" if form == "vmf" else "L-BFGS-B",
                 options=dict(maxiter=250 if form == "vmf" else 300))
    return dict(zip(NAMES[form], r.x)), r.fun


rng = np.random.default_rng(0)
pool_ev = np.flatnonzero(pre & (hl_e >= 1)); pop_ev = rng.choice(pool_ev, min(120000, len(pool_ev)), replace=False)
vfit = np.flatnonzero(pre & (hl_e >= 1) & (hl_e <= 4))
say(f"pre-C4 events h>=1 {len(pool_ev):,} (pop fit sample {len(pop_ev):,}); h 1-4: " + " ".join(f"k{k}={int(((hl_e == k) & pre).sum())}" for k in range(1, 5)))
pev = T["r_ev"][ri].reshape(-1, 10)[:, 0]; khl = hl_e[pev]; cm_ev = (khl >= 1) & (khl <= 4)
vd = event_data(pev[cm_ev], val=True)
scores = {}
for form in ("rocchio", "vmf"):
    pp, f = fit(pop_ev if form == "rocchio" else pop_ev[:8000], form)
    say(f"{form} pop fit: {({k: round(v, 3) for k, v in pp.items()})} nll {f:.4f}")
    sc_pop = util(pp, vd, form)
    sc_k = np.zeros_like(sc_pop)
    for k in range(1, 5):
        ek = vfit[hl_e[vfit] == k]
        if form == "vmf":
            ek = ek[:8000]
        pk, f = fit(ek, form)
        say(f"{form} k={k} fit ({len(ek):,} events): {({a: round(b, 3) for a, b in pk.items()})} nll {f:.4f}")
        mk = vd["k"] == k
        sub = {a: (b[mk] if isinstance(b, np.ndarray) and len(b) == len(mk) else b) for a, b in vd.items()}
        sc_k[mk] = util(pk, sub, form)
    for nm, sc in (("pop", sc_pop), ("perk", sc_k)):
        full = np.zeros((E, 10)); full[cm_ev] = sc; scores[f"{form}_{nm}"] = full.ravel()

cm = np.repeat(cm_ev, 10)
print("\nwithin-event AUC by exact k (val pool rows): blend vs proxy scores")
for nm, s_ in {"blend": blend, **scores}.items():
    print(f"  {nm:14s} " + " ".join(f"k{k}:{within_auc(s_, y, np.repeat(khl == k, 10)):.4f}" for k in range(1, 5))
          + f"  h1-4:{within_auc(s_, y, cm):.4f}")

off = norm.ppf(np.clip(blend, 1e-6, 1 - 1e-6))
fold = np.repeat(np.random.default_rng(0).integers(0, 4, E), 10); G = np.r_[-0.3:0.301:0.01]
uimp = cv["uimp"]


def cen(v, m):
    w = v.reshape(E, 10); w = (w - w.mean(1, keepdims=True)).ravel() * m
    return w / (w[m].std() + 1e-12)


def gate(z, tag):
    d, gs, oof = [], [], off.copy()
    for f in range(4):
        tr, te = fold != f, fold == f
        g = max(G, key=lambda g: AUC(y[tr], off[tr] + g * z[tr]))
        d.append(AUC(y[te], off[te] + g * z[te]) - AUC(y[te], off[te])); gs.append(round(float(g), 2)); oof[te] = off[te] + g * z[te]
    d = np.array(d); print(f"  {tag:36s} {d.mean():+.6f} folds {np.round(d, 5)} ({(d > 0).sum()}/4 > 0) g {gs}", flush=True)
    return d, oof


print("\nresidual gate probit(rank(blend)) + g*z on cohort rows, 4 user folds (g on 3, held-out 4th), global delta")
res = {}
for nm, s_ in scores.items():
    for cn, m in (("h1-4", cm), ("h1-4 & u_imp=0", cm & (uimp == 0)), ("h1-4 & u_imp 1-20", cm & (uimp >= 1) & (uimp <= 20))):
        res[(nm, cn)] = gate(cen(s_, m), f"{nm} on {cn}")
gate(cen(np.random.default_rng(1).normal(size=n), cm), "noise on h1-4")
best = max(res, key=lambda k: res[k][0].mean())
print(f"best: {best} {res[best][0].mean():+.6f}")
np.save("data/fm_f5r_va.npy", res[best][1])
# F1-style cross-fit: event halves, 2 repeats x 2 (fm_gate layout), g on one half, scored on the other
rng2 = np.random.default_rng(0); halves = []
for rep in range(2):
    hh = np.repeat(rng2.random(E) < 0.5, 10); halves += [hh, ~hh]
print("cross-fit on event halves (F1 style):")
for key_ in sorted(res, key=lambda k: -res[k][0].mean())[:4]:
    nm_, cn_ = key_; m_ = {"h1-4": cm, "h1-4 & u_imp=0": cm & (uimp == 0), "h1-4 & u_imp 1-20": cm & (uimp >= 1) & (uimp <= 20)}[cn_]
    z_ = cen(scores[nm_], m_); d_ = []
    for tr in halves:
        g_ = max(G, key=lambda g: AUC(y[tr], off[tr] + g * z_[tr])); te = ~tr
        d_.append(AUC(y[te], off[te] + g_ * z_[te]) - AUC(y[te], off[te]))
    d_ = np.array(d_); print(f"  {nm_} on {cn_}: {d_.mean():+.6f} folds {np.round(d_, 5)} ({(d_ > 0).sum()}/4 > 0)")
print("cohort breakdown, best OOF vs blend:")
for line in cohort_table(y, {"blend": blend, "f5best": res[best][1]}, coh):
    print("   ", line)
say("wrote data/fm_f5r_va.npy")
