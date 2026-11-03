#!/usr/bin/env python3
"""CYCLE2 pre-test: user-side group profiles aimed at light users, residual over combo6 (box3 resmine/j29 shallow harness).

Everything from data/train.npz with information < C4 = 1737676800 only (asserted) plus the row's own event history:
  click log = deduped (user, item) of train clicks in events < C4 + history clicks (h_ts < C4) of events < C4 and of the
  scored val events themselves (their own warm-up history; the only place a cold user's warm-up clicks exist).
  impressions = train rows of events < C4. Groups = k-means on the pre-C4 impression SVD (box3_g6 recipe, val slates
  NOT added) at K 10/20/40/80; popularity strata = deciles of pre-C4 distinct clickers.
Arms (all vs the calibrated combo6 control; folds hash(ev) % 4):
  G   own click share over exposure groups (G6-ex re-built here; reference, combo6 contains G6)
  N   2-hop neighbourhood profile: for each of the user's clicked items j, the clickers of j (leave-one-out of the user),
      their normalised group click profiles averaged; share/lift/rank/gap of the candidate's group (light users borrow)
  NB  N blended with own share by confidence: (n_ug + 5 * N_ug) / (n_u + 5)
  P   popularity-stratum profile: own decile share + its 2-hop version (b11's own version was +0.00002 over G6)
  S   skip-share profile: the user's distribution of skips (clicked events only) over groups, own + 2-hop, and
      click share / skip share log-ratio
  python -P tools/loop/mg_c2_pretest.py
"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = "C:/Users/luka/magpie"; os.chdir(ROOT)
t0 = time.time(); C4 = 1737676800; NU, NI = 54456, 50000; NT = int(os.environ.get("NT", 10))
say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); Z = np.load("C:/Users/luka/magpie_pool/pool_r6_rg.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
assert r_user.max() < NU and r_item.max() < NI and h_item.max() < NI
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; ev = r_ev[vri]; n = len(vri)
vu = r_user[vri].astype(np.int64); vi = r_item[vri].astype(np.int64)
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
assert np.array_equal(np.load("audit_dl/dl1/ex/va_rowidx.npy"), vri)
assert (e_ts[ev] >= C4).all() and (np.diff(ev.reshape(-1, 10), axis=1) == 0).all()
assert np.array_equal(y, r_click[vri])
c6 = np.load("audit_dl/dl1/ex/combo6_va.npy").astype(np.float64); base = pd.Series(c6).rank().values / n

# ---------------- pre-C4 information only
pre_ev = e_ts < C4; pre = pre_ev[r_ev]
bu, bi = r_user[pre].astype(np.int64), r_item[pre].astype(np.int64)
assert e_ts[r_ev[pre]].max() < C4
hev = np.repeat(np.arange(len(e_ts)), np.diff(h_off)); hu = e_user[hev].astype(np.int64)
vev = np.unique(ev); own = np.zeros(len(e_ts), bool); own[vev] = True
hk = (h_ts < C4) & (pre_ev[hev] | own[hev])
ck = pre & (r_click == 1)
cu = np.r_[hu[hk], r_user[ck]].astype(np.int64); ci = np.r_[h_item[hk], r_item[ck]].astype(np.int64)
cts = np.r_[h_ts[hk], e_ts[r_ev[ck]]]; assert cts.max() < C4
key = np.unique(cu * NI + ci); cu, ci = key // NI, key % NI          # deduped (user, item) clicks < C4
say(f"click log {len(key):,} distinct cells (< C4); impressions {len(bu):,}")
n_clk_u = np.bincount(cu, minlength=NU).astype(float); n_clk_i = np.bincount(ci, minlength=NI).astype(float)
A = sp.csr_matrix((np.ones(len(cu)), (cu, ci)), shape=(NU, NI))
# skips: non-clicked rows of clicked pre-C4 events
evc = np.zeros(len(e_ts), bool); evc[r_ev[ck]] = True
sk = pre & (r_click == 0) & evc[r_ev]; su, si = r_user[sk].astype(np.int64), r_item[sk].astype(np.int64)
n_sk_u = np.bincount(su, minlength=NU).astype(float)

# cohorts
h_len = np.diff(h_off)[ev]; light = h_len <= 4
Yv = y.reshape(-1, 10); hc = Yv.sum(1) == 1
clk_item = (vi.reshape(-1, 10) * Yv).sum(1); rare_ev = n_clk_i[clk_item] <= 5
light_ev = light.reshape(-1, 10)[:, 0]
say(f"val rows {n:,}; light rows {light.mean():.3f}; clicked events {hc.sum():,} (light {(hc & light_ev).sum():,}, "
    f"rare-clicked {(hc & rare_ev).sum():,})")

# ---------------- exposure groups (box3_g6 recipe on pre-C4 impressions only)
kk = np.unique(bu * NI + bi); Lu, Li = kk // NI, kk % NI
M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); o = np.argsort(-s)
Fi = Vt[o].T * np.sqrt(s[o]); Fi = Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)
top = np.argsort(-np.bincount(bi, minlength=NI))[:8000]
GR = {K: KMeans(K, n_init=4, random_state=0).fit(Fi[top, 1:20]).predict(Fi[:, 1:20]) for K in (10, 20, 40, 80)}
pop = np.searchsorted(np.quantile(n_clk_i[n_clk_i > 0], np.linspace(0.1, 0.9, 9)), n_clk_i, side="right")
pop[n_clk_i == 0] = 0; GR["pop"] = pop
say("groups ready")

D = pd.DataFrame({"e": ev}); g = lambda x: pd.Series(x).groupby(ev)


def prof(uu, ii, grp, K):
    return sp.csr_matrix((np.ones(len(uu)), (uu, grp[ii])), shape=(NU, K)).toarray()


def twohop(Q):
    """LOO 2-hop: for user u, mean over clicked items j (with >= 2 clickers) of the mean profile of j's OTHER clickers."""
    S = A.T @ Q                                                 # NI x K, sum of clicker profiles
    w = np.where(n_clk_i > 1, 1 / np.maximum(n_clk_i - 1, 1), 0.0)
    Aw = A @ sp.diags(w)
    B = Aw @ S - Q * np.asarray(Aw.sum(1))                      # remove the user's own profile from each item sum
    nj = np.asarray((A @ sp.diags((n_clk_i > 1).astype(float))).sum(1)).ravel()
    return B / np.maximum(nj, 1)[:, None], nj


def cols(tag, share, prior):
    D[f"{tag}"] = share; D[f"{tag}_lift"] = np.log(np.maximum(share, 1e-6) / prior)
    D[f"{tag}_rk"] = g(share).rank(pct=True).values; D[f"{tag}_dmax"] = share - g(share).transform("max").values
    return [tag, f"{tag}_lift", f"{tag}_rk", f"{tag}_dmax"]


ARM = {"G": [], "N": [], "NB": [], "P": [], "S": []}
for K in (10, 20, 40, 80, "pop"):
    grp = GR[K]; KK = grp.max() + 1; gi = grp[vi]
    Cn = prof(cu, ci, grp, KK); prior = np.bincount(grp[ci], minlength=KK) / len(ci)
    own_s = (Cn[vu, gi] + 2 * prior[gi]) / (n_clk_u[vu] + 2)
    Q = Cn / np.maximum(Cn.sum(1, keepdims=True), 1); B, nj = twohop(Q)
    nb = np.where(nj[vu] > 0, B[vu, gi], prior[gi]); nb = np.maximum(nb, 1e-6)
    blend = (Cn[vu, gi] + 5 * nb) / (n_clk_u[vu] + 5)
    tg = f"k{K}"
    if K == "pop":
        ARM["P"] += cols(f"{tg}_own", own_s, prior[gi]) + cols(f"{tg}_nb", nb, prior[gi])
        continue
    ARM["G"] += cols(f"{tg}_own", own_s, prior[gi])
    ARM["N"] += cols(f"{tg}_nb", nb, prior[gi])
    ARM["NB"] += cols(f"{tg}_bl", blend, prior[gi])
    if K in (20, 40):
        Sn = prof(su, si, grp, KK); sprior = np.bincount(grp[si], minlength=KK) / len(si)
        sk_s = (Sn[vu, gi] + 2 * sprior[gi]) / (n_sk_u[vu] + 2)
        Bs, _ = twohop(Sn / np.maximum(Sn.sum(1, keepdims=True), 1))
        sk_nb = np.where(nj[vu] > 0, Bs[vu, gi], sprior[gi])
        ARM["S"] += cols(f"{tg}_sk", sk_s, sprior[gi]) + cols(f"{tg}_sknb", np.maximum(sk_nb, 1e-6), sprior[gi])
        D[f"{tg}_cs_ratio"] = np.log(own_s / sk_s); ARM["S"].append(f"{tg}_cs_ratio")
D["n_clk_u"] = n_clk_u[vu]; D["nj"] = nj[vu]
for k_ in ("N", "NB", "P", "S"): ARM[k_] += ["n_clk_u", "nj"]
ARM["G"] += ["n_clk_u"]
say("columns ready: " + ", ".join(f"{k}={len(v)}" for k, v in ARM.items()))


def wauc(sc, emask=None):
    S_ = np.asarray(sc).reshape(-1, 10); m = hc if emask is None else hc & emask; S_, Y_ = S_[m], Yv[m]
    ps = (S_ * Y_).sum(1, keepdims=True); return float(((S_ < ps).sum(1) + 0.5 * ((S_ == ps).sum(1) - 1)).mean() / 9)


for c in ("k20_own", "k20_nb", "k20_bl", "kpop_nb", "k20_sk"):
    print(f"standalone within {c:9s} all {wauc(D[c].values):.4f} light {wauc(D[c].values, light_ev):.4f}")

zb = norm.ppf((pd.Series(base).rank().values - 0.5) / n)
ZB = np.c_[zb, zb ** 2, base - g(base).transform("max").values, np.log(g(base).transform("sum").values)]
P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=NT, verbose=-1, seed=0)
RS = (250, 500)
fa = lambda sc: np.array([roc_auc_score(y[fold == f], sc[fold == f]) for f in range(4)])
lr_ = np.repeat(light_ev, 10)


def cv(cols_):
    oof = {r_: np.zeros(n) for r_ in RS}
    for f in range(4):
        tr, te = fold != f, fold == f; lr = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = lr.decision_function(ZB[tr]), lr.decision_function(ZB[te])
        if not cols_:
            for r_ in RS: oof[r_][te] = b
            continue
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols_].values, y[tr], init_score=a), max(RS))
        for r_ in RS: oof[r_][te] = b + bst.predict(D.loc[te, cols_].values, num_iteration=r_, raw_score=True)
    return oof


arms = {"cal": [], "G": ARM["G"], "N": ARM["N"], "NB": ARM["NB"], "G+N": ARM["G"] + ARM["N"], "P": ARM["P"],
        "S": ARM["S"], "N+P+S": sorted(set(ARM["N"] + ARM["P"] + ARM["S"]))}
O = {}
for k_, c_ in arms.items():
    O[k_] = cv(c_); say(f"arm {k_} done ({len(c_)} cols)")
print(f"\ncombo6 raw {roc_auc_score(y, c6):.5f}; within all {wauc(base):.5f} light {wauc(base, light_ev):.5f} "
      f"rare {wauc(base, rare_ev):.5f}; light-row global {roc_auc_score(y[lr_], c6[lr_]):.5f}")
for r_ in RS:
    ref = O["cal"][r_]; a0 = roc_auc_score(y, ref); f0 = fa(ref)
    print(f"R{r_} cal AUC {a0:.5f} within all {wauc(ref):.5f} light {wauc(ref, light_ev):.5f} rare {wauc(ref, rare_ev):.5f}")
    for k_ in arms:
        if k_ == "cal": continue
        sc = O[k_][r_]; df = fa(sc) - f0
        print(f"R{r_} {k_:6s}-cal global {roc_auc_score(y, sc) - a0:+.5f} folds {np.round(df * 1e5).astype(int)} "
              f"({(df > 0).sum()}/4) | within all {wauc(sc) - wauc(ref):+.5f} light {wauc(sc, light_ev) - wauc(ref, light_ev):+.5f} "
              f"rare {wauc(sc, rare_ev) - wauc(ref, rare_ev):+.5f} | light-row global "
              f"{roc_auc_score(y[lr_], sc[lr_]) - roc_auc_score(y[lr_], ref[lr_]):+.5f}")
say("done")
