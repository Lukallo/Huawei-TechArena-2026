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
FSALT = int(os.environ.get("FSALT", 0))
fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4 if FSALT == 0 else np.random.default_rng(FSALT).integers(0, 4, len(e_ts))[ev]
assert np.array_equal(np.load("audit_dl/dl1/ex/va_rowidx.npy"), vri)
assert (e_ts[ev] >= C4).all() and (np.diff(ev.reshape(-1, 10), axis=1) == 0).all()
assert np.array_equal(y, r_click[vri])
BASE = os.environ.get("BASE", "combo6")
if BASE in ("combo8", "combo9"):
    assert np.array_equal(np.load(f"audit_dl/{BASE}/x/va_rowidx.npy", allow_pickle=False), vri)
    c6 = np.load(f"audit_dl/{BASE}/x/{BASE}_va.npy", allow_pickle=False).astype(np.float64).ravel()
else:
    c6 = np.load("audit_dl/dl1/ex/combo6_va.npy", allow_pickle=False).astype(np.float64)
assert len(c6) == n; base = pd.Series(c6).rank().values / n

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

# ======================================================================== CYCLE 2b additions (CYCLE2_FABLE H1/H2)
# J29 clicker-centroid columns (box/box3_j29.py recipe) + H2 clicker-agreement concentration kappa_i, both from the same
# deduped pre-C4 click log and the C4 K24 sphere-8 item vectors (sphfit_c1737676800_k24_lw.npy, J29's lineage).
from scipy.special import ive
V8 = np.load("data/sphfit_c1737676800_k24_lw.npy").astype(np.float64); DV = V8.shape[1]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
V8 = unit(V8)
Usum = np.zeros((NU, DV)); np.add.at(Usum, cu, V8[ci]); U8 = unit(Usum)
Si = np.zeros((NI, DV)); np.add.at(Si, ci, U8[cu]); n_i = n_clk_i.copy()        # sum of clickers' unit vectors
ownc = np.isin(vu * NI + vi, key)                                                # scored user clicked i before C4 (LOO)
Sl = Si[vi] - np.where(ownc[:, None], U8[vu], 0.0); nl = n_i[vi] - ownc
has = nl > 0; ccv = unit(Sl)
ftc = (U8[vu] * V8[vi]).sum(1)
D["cc_cos"] = np.where(has, (U8[vu] * ccv).sum(1), np.nan); D["cc_n"] = nl
D["cc_gap"] = D.cc_cos - ftc; D["cc_rk"] = D.groupby("e")["cc_cos"].rank(pct=True)
CC = ["cc_cos", "cc_n", "cc_gap", "cc_rk"]


def kap_from(Snorm, nn):
    """sph_kappa estimator (dim 8) with a bias-corrected resultant (E|sum|^2 = n under uniform: rho^2 = (nR^2-1)/(n-1));
    the uncorrected R = 1 at n = 1 would give every single-clicker item the largest confidence."""
    R = np.where(nn > 0, Snorm / np.maximum(nn, 1), 0.0)
    rc = np.sqrt(np.clip((nn * R ** 2 - 1) / np.maximum(nn - 1, 1), 0, 0.98 ** 2)) * (nn >= 2)
    k = rc * (DV - rc ** 2) / (1 - rc ** 2) * nn / (nn + 3)
    A_ = ive(DV / 2, np.maximum(k, 1e-6)) / ive(DV / 2 - 1, np.maximum(k, 1e-6))
    return R, rc, k, A_


Rr, Rc, Ki, Ai = kap_from(np.linalg.norm(Sl, axis=1), nl)                      # LOO, per row
_, _, Kall, Aall = kap_from(np.linalg.norm(Si, axis=1), n_i)                     # item-level, for history weights
A8 = lambda k: ive(DV / 2, np.maximum(k, 1e-6)) / ive(DV / 2 - 1, np.maximum(k, 1e-6))
Aicl = A8(2 * n_i)                                                               # production form A8(2 x icl)
cu3 = np.r_[hu[hk], r_user[ck]].astype(np.int64); ci3 = np.r_[h_item[hk], r_item[ck]].astype(np.int64)
k3 = pd.DataFrame({"u": cu3, "i": ci3, "t": cts}).drop_duplicates()
clicks_i = np.bincount(k3.i.values, minlength=NI).astype(float)                  # (u, i, ts)-deduped clicks
D["i_R"] = Rr; D["i_Rc"] = Rc; D["i_kap"] = Ki; D["i_A"] = Ai; D["ft_cos"] = ftc; D["ft_cos_A"] = Ai * ftc
D["ft_cos_Aicl"] = A8(2 * nl) * ftc
D["i_rep_frac"] = np.where(clicks_i[vi] > 0, 1 - n_i[vi] / np.maximum(clicks_i[vi], 1), np.nan)
D["i_nl"] = nl
KI = ["i_R", "i_Rc", "i_kap", "i_A", "ft_cos", "ft_cos_A", "ft_cos_Aicl", "i_rep_frac", "i_nl"]


def log_cd(k):
    k = np.maximum(k, 1e-6); return (DV / 2 - 1) * np.log(k) - (np.log(ive(DV / 2 - 1, k)) + k)


BT = 6.7
for tg, W_, Ac in (("icl", Aicl, A8(2 * nl)), ("kap", Aall, Ai)):
    Mu = np.zeros((NU, DV)); np.add.at(Mu, cu, V8[ci] * W_[ci][:, None]); Mu *= BT  # user Rocchio, weighted history
    Mr = Mu[vu] - np.where(ownc[:, None], BT * W_[vi][:, None] * V8[vi], 0.0)        # drop own click of the candidate
    k1 = np.linalg.norm(Mr, axis=1); k2 = np.linalg.norm(Mr + BT * Ac[:, None] * V8[vi], axis=1)
    D[f"pp_{tg}"] = log_cd(k1) - log_cd(k2); D[f"u_res_{tg}"] = k1 / BT / np.maximum(n_clk_u[vu], 1)
    D[f"pp_{tg}_rk"] = D.groupby("e")[f"pp_{tg}"].rank(pct=True)
D["pp_diff"] = D.pp_kap - D.pp_icl
KU = ["pp_icl", "pp_kap", "pp_diff", "u_res_icl", "u_res_kap", "pp_icl_rk", "pp_kap_rk"]
rare_row = n_clk_i[vi] <= 5
say(f"cc/kappa columns ready; own-click rows {ownc.mean():.4f}, 0-LOO-clicker rows {(~has).mean():.4f}, "
    f"kappa median (n>=2) {np.median(Ki[nl >= 2]):.2f}, A median {np.median(Ai[nl >= 2]):.3f}")
for c in ("cc_cos", "ft_cos", "ft_cos_A", "ft_cos_Aicl", "pp_icl", "pp_kap"):
    v_ = np.nan_to_num(D[c].values, nan=-9)
    print(f"standalone within {c:11s} all {wauc(v_):.4f} light {wauc(v_, light_ev):.4f} rare {wauc(v_, rare_ev):.4f}")

# ======================================================================== CYCLE 8 H8: estimator-disagreement columns
# sALS K16 (work_c5/real_sals16.npy: clicks/skips strictly < C4, mg_c5_avgsals recipe) aligned onto sphfit K24 by lstsq on
# items with >= 10 click cells; avg = unit(0.65 sph + 0.35 sALS_aligned) (the J46 vectors).
Qs_ = unit(np.load("work_c5/real_sals16.npy").astype(np.float64)); gq = n_clk_i >= 10
Qa = unit(Qs_ @ np.linalg.lstsq(Qs_[gq], V8[gq], rcond=None)[0]); Va = unit(0.65 * V8 + 0.35 * Qa)
Ua = np.zeros((NU, DV)); np.add.at(Ua, cu, Va[ci]); Ua = unit(Ua)
Uq = np.zeros((NU, DV)); np.add.at(Uq, cu, Qa[ci]); Uq = unit(Uq)
D["ad_s"] = (Ua[vu] * Va[vi]).sum(1); D["ad_gap"] = D.ad_s - ftc; D["ad_icos"] = (V8 * Qa).sum(1)[vi]
D["ad_q"] = (Uq[vu] * Qa[vi]).sum(1); D["ad_qgap"] = D.ad_q - ftc; D["ad_rk"] = D.groupby("e")["ad_s"].rank(pct=True)
AD = ["ad_s", "ad_gap", "ad_icos", "ad_q", "ad_qgap", "ad_rk"]
for c in AD[:5]:
    print(f"standalone within {c:8s} all {wauc(D[c].values):.4f} light {wauc(D[c].values, light_ev):.4f} rare {wauc(D[c].values, rare_ev):.4f}")

# ======================== CYCLE 9 (Fable H1/H2)
hca = Yv.any(1)   # event has-click (Fable code calls it hc)
# ---- CYCLE 9 H1: user x context has-click propensity, events < C4 only (hc = evc, pre-C4 clicked events)
e_tb = T["e_tb"].astype(np.int64); e_dt = T["e_dt"].astype(np.int64); NTB, NDT = int(e_tb.max()) + 1, int(e_dt.max()) + 1
E_ = np.where(pre_ev)[0]; uE = e_user[E_].astype(np.int64); hE = evc[E_].astype(float)
n_ev_u = np.bincount(uE, minlength=NU).astype(float); n_hc_u = np.bincount(uE, weights=hE, minlength=NU)
r0 = hE.mean(); r_u = (n_hc_u + 2 * r0) / (n_ev_u + 2); lg = lambda p: np.log(p / (1 - p))
def ctx_cols(tag, cE, cV, K):
    key = uE * K + cE
    n_uc = np.bincount(key, minlength=NU * K).astype(float).reshape(NU, K)
    h_uc = np.bincount(key, weights=hE, minlength=NU * K).reshape(NU, K)
    glob = (h_uc.sum(0) + 1) / (n_uc.sum(0) + 2); share_g = (n_uc.sum(0) + 1) / (n_uc.sum() + K)
    nu_c, hu_c = n_uc[vu, cV], h_uc[vu, cV]; r_uc = (hu_c + 3 * r_u[vu]) / (nu_c + 3)
    D[f"{tag}_lift"] = lg(r_uc) - lg(r_u[vu]); D[f"{tag}_n"] = nu_c; D[f"{tag}_glob"] = glob[cV]
    D[f"{tag}_share"] = np.log((nu_c + 1) / (n_ev_u[vu] + K)) - np.log(share_g[cV])   # label-free: usual context?
    return [f"{tag}_lift", f"{tag}_n", f"{tag}_glob", f"{tag}_share"]
D["n_ev_u_"] = n_ev_u[vu]; D["r_u_"] = r_u[vu]; UC0 = ["n_ev_u_", "r_u_"]            # control arm (own-record only)
UTB = UC0 + ctx_cols("utb", e_tb[E_], e_tb[ev], NTB) + ctx_cols("udt", e_dt[E_], e_dt[ev], NDT) \
          + ctx_cols("utd", e_tb[E_] * NDT + e_dt[E_], e_tb[ev] * NDT + e_dt[ev], NTB * NDT)
ok = (D.n_ev_u_.values >= 20) & (D.utb_n.values >= 5)
for c in ("utb_lift", "udt_lift", "utd_lift", "utb_share"):
    print(f"H1 standalone event has-click AUC {c}: all {roc_auc_score(hca, D[c].values[::10]):.4f} "
          f"n_ev>=20&n_c>=5 {roc_auc_score(hca[ok[::10]], D[c].values[::10][ok[::10]]):.4f}")
# ---- CYCLE 9 H2: segment has-click prior (pre-C4 impressions define the mixture; rates LOO by user)
from sklearn.neighbors import NearestNeighbors
GP = list(UC0)
for K in (20, 80):
    grp = GR[K]; KK = grp.max() + 1
    UGk = np.zeros((NU, KK)); np.add.at(UGk, (bu, grp[bi]), 1); P_ = UGk / np.maximum(UGk.sum(1, keepdims=True), 1)
    Hg = (P_ * n_hc_u[:, None]).sum(0); Ng = (P_ * n_ev_u[:, None]).sum(0)
    rg = (Hg + 50 * r0) / (Ng + 50); se = np.sqrt(r0 * (1 - r0) / np.maximum(Ng, 1))
    print(f"H2 K{K} group has-click rates: sd {rg.std():.4f} range {rg.min():.3f}-{rg.max():.3f} | binomial SE median {np.median(se):.4f}")
    rg_loo = (Hg[None] - P_ * n_hc_u[:, None] + 50 * r0) / (Ng[None] - P_ * n_ev_u[:, None] + 50)
    own = (P_ * rg_loo).sum(1)
    Ps = np.zeros((n // 10, KK)); np.add.at(Ps, (np.repeat(np.arange(n // 10), 10), grp[vi]), 0.1)
    slate = (Ps * rg[None]).sum(1).repeat(10); has_imp = UGk.sum(1)[vu] > 0
    prior = np.where(has_imp, own[vu], slate)
    D[f"gp{K}"] = lg(prior) - lg(r0); D[f"gp{K}_slate"] = lg(slate) - lg(r0)
    D[f"gp{K}_post"] = lg((n_hc_u[vu] + 5 * prior) / (n_ev_u[vu] + 5)) - lg((n_hc_u[vu] + 5 * r0) / (n_ev_u[vu] + 5))
    GP += [f"gp{K}", f"gp{K}_slate", f"gp{K}_post"]
Ue = np.asarray(Mn @ Fi); Ue = Ue / (np.linalg.norm(Ue, axis=1, keepdims=True) + 1e-9)       # user exposure factors
act = np.where(np.asarray(Mn.sum(1)).ravel() > 0)[0]
nn = NearestNeighbors(n_neighbors=51).fit(Ue[act, 1:20]); _, nb = nn.kneighbors(Ue[act, 1:20]); nb = act[nb[:, 1:]]
kh = np.full(NU, r0); kh[act] = (n_hc_u[nb].sum(1) + 20 * r0) / (n_ev_u[nb].sum(1) + 20)
D["knn_hc"] = lg(kh[vu]) - lg(r0); GP.append("knn_hc")
Ut = np.zeros((NU, DV)); np.add.at(Ut, cu, V8[ci]); tact = np.where(n_clk_u > 0)[0]          # taste-space neighbours (control)
Ut = Ut / (np.linalg.norm(Ut, axis=1, keepdims=True) + 1e-9)
_, nbt = NearestNeighbors(n_neighbors=51).fit(Ut[tact]).kneighbors(Ut[tact]); nbt = tact[nbt[:, 1:]]
th = np.full(NU, r0); th[tact] = (n_hc_u[nbt].sum(1) + 20 * r0) / (n_ev_u[nbt].sum(1) + 20)
D["tnn_hc"] = lg(th[vu]) - lg(r0); GP.append("tnn_hc")
cold = (n_ev_u[vu] == 0)[::10]
for c in ("gp20", "gp80", "gp20_slate", "knn_hc", "tnn_hc"):
    print(f"H2 standalone event has-click AUC {c}: all {roc_auc_score(hca, D[c].values[::10]):.4f} u_imp=0 {roc_auc_score(hca[cold], D[c].values[::10][cold]):.4f}")

zb = norm.ppf((pd.Series(base).rank().values - 0.5) / n)
ZB = np.c_[zb, zb ** 2, base - g(base).transform("max").values, np.log(g(base).transform("sum").values)]
P = dict(objective="binary", learning_rate=0.01, num_leaves=7, min_data_in_leaf=2000, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=NT, verbose=-1, seed=int(os.environ.get("SEED", 0)))
RS = (250, 500)
fa = lambda sc: np.array([roc_auc_score(y[fold == f], sc[fold == f]) for f in range(4)])
lr_ = np.repeat(light_ev, 10)
sig = lambda z: 1 / (1 + np.exp(-z))
esum = lambda p: p.reshape(-1, 10).sum(1).repeat(10)
B0 = np.zeros(n)                                     # per-fold calibrated base logit (OOF)
for f in range(4):
    tr, te = fold != f, fold == f
    B0[te] = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr]).decision_function(ZB[te])
p0 = sig(B0); S0 = esum(p0)


def proj(z1):
    """share-only: keep the calibrated base's event sums, take within-event shares from the residual model."""
    p1 = sig(z1); return S0 * p1 / esum(p1)


def cv(cols_):
    oof = {r_: np.zeros(n) for r_ in RS}
    for f in range(4):
        tr, te = fold != f, fold == f; lr = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        a, b = lr.decision_function(ZB[tr]), lr.decision_function(ZB[te])
        bst = lgb.train(P, lgb.Dataset(D.loc[tr, cols_].values, y[tr], init_score=a), max(RS))
        for r_ in RS: oof[r_][te] = b + bst.predict(D.loc[te, cols_].values, num_iteration=r_, raw_score=True)
    return oof


AR = os.environ.get("ARMS", "cc,N,NB,P,S,cc+N,K,KU,K+cc")
defs = {"cc": CC, "N": ARM["N"], "NB": ARM["NB"], "P": ARM["P"], "S": ARM["S"], "cc+N": CC + ARM["N"],
        "K": KI, "KU": KI + KU, "K+cc": KI + CC, "U": KU,
        "K0": ["ft_cos", "ft_cos_Aicl", "i_rep_frac", "i_nl"], "Kk": ["i_R", "i_Rc", "i_kap", "i_A", "ft_cos_A"],
        "UC0": UC0, "UTB": UTB, "GP": GP, "AD": AD, "AD+K": AD + KI, "NB+cc": ARM["NB"] + CC, "NB+cc+N": ARM["NB"] + CC + ARM["N"]}
arms = {k: defs[k] for k in AR.split(",") if k}
ref = B0; a0 = roc_auc_score(y, ref); f0 = fa(ref); rr_ = rare_row
w0 = {k: wauc(ref, m) for k, m in (("all", None), ("light", light_ev), ("rare", rare_ev))}
print(f"\ncombo6 raw {roc_auc_score(y, c6):.5f}; calibrated control {a0:.5f} folds {np.round(f0, 5)}; within all "
      f"{w0['all']:.5f} light {w0['light']:.5f} rare {w0['rare']:.5f}; light-row {roc_auc_score(y[lr_], ref[lr_]):.5f} "
      f"rare-row {roc_auc_score(y[rr_], ref[rr_]):.5f} (rare rows {rr_.mean():.4f})")
assert np.allclose(proj(B0), p0)                     # projected control == calibrated control


# ---------------- CYCLE 3 S3: order-only read-out (CYCLE3_FABLE S3)
def oproj(z1, pb=None):                      # order-only: base values, residual order
    Pb = (p0 if pb is None else pb).reshape(-1, 10); Zr = np.asarray(z1).reshape(-1, 10)
    srt = -np.sort(-Pb, axis=1); rk = np.argsort(np.argsort(-Zr, axis=1, kind="stable"), axis=1)
    return np.take_along_axis(srt, rk, axis=1).ravel()


assert np.allclose(oproj(B0), p0)
def osoft(z1, lam): return oproj(B0 + lam * (z1 - B0))


def oguard(z1, tau):
    """order-only, then flatten the event's profile toward its mean by tau x (1 - within Spearman(B0, z1))."""
    po = oproj(z1).reshape(-1, 10)
    ra = np.argsort(np.argsort(B0.reshape(-1, 10), axis=1), axis=1).astype(float)
    rb = np.argsort(np.argsort(np.asarray(z1).reshape(-1, 10), axis=1), axis=1).astype(float)
    ra -= 4.5; rb -= 4.5; rho = (ra * rb).sum(1) / (ra * ra).sum(1)
    sh = 1 - tau * (1 - rho)[:, None]; m_ = po.mean(1, keepdims=True)
    return (m_ + sh * (po - m_)).ravel()


evf = fold.reshape(-1, 10)[:, 0]


def crank(sc):                                # rank (0 = top) of the clicked row in clicked events
    S_ = np.asarray(sc).reshape(-1, 10)[hc]; ps = (S_ * Yv[hc]).sum(1, keepdims=True); return (S_ > ps).sum(1)


r_base = crank(B0)


def promo(tag, z1):
    d = r_base - crank(z1); s_ = []
    for nm, m in (("all", np.ones(hc.sum(), bool)), ("light", light_ev[hc]), ("rare", rare_ev[hc])):
        s_.append(f"{nm} +{(d[m] > 0).sum()}/-{(d[m] < 0).sum()}")
    pf = [f"{(d[evf[hc] == f] > 0).sum() - (d[evf[hc] == f] < 0).sum():+d}" for f in range(4)]
    print(f"{'':22s} promo/demo {'; '.join(s_)} | net per fold {pf} | mean|move| {np.abs(d).mean():.3f}", flush=True)


def rep(tag, sc):
    df = fa(sc) - f0
    print(f"{tag:22s} global {roc_auc_score(y, sc) - a0:+.5f} folds {np.round(df * 1e5).astype(int)} ({(df > 0).sum()}/4) | "
          f"within all {wauc(sc) - w0['all']:+.5f} light {wauc(sc, light_ev) - w0['light']:+.5f} rare "
          f"{wauc(sc, rare_ev) - w0['rare']:+.5f} | light-row {roc_auc_score(y[lr_], sc[lr_]) - roc_auc_score(y[lr_], ref[lr_]):+.5f} "
          f"rare-row {roc_auc_score(y[rr_], sc[rr_]) - roc_auc_score(y[rr_], ref[rr_]):+.5f}", flush=True)


for k_, c_ in arms.items():
    O = cv(c_)
    for r_ in RS:
        rep(f"R{r_} {k_} plain", O[r_]); rep(f"R{r_} {k_} proj", proj(O[r_]))
        rep(f"R{r_} {k_} oproj", oproj(O[r_])); promo(f"R{r_} {k_}", O[r_])
        if os.environ.get("S3X", "1") == "1":
            for lam in (0.5, 2.0): rep(f"R{r_} {k_} osoft{lam}", osoft(O[r_], lam))
            for tau in (0.25, 0.5): rep(f"R{r_} {k_} oguard{tau}", oguard(O[r_], tau))
    say(f"arm {k_} done ({len(c_)} cols)")
if os.environ.get("NOMIX", "0") == "1":
    say("done (no mix)"); sys.exit(0)

# ---------------- share-only pool mix (no new columns): pool within-shares on repeat / off-top-group rows, combo6 sums
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
rkf = lambda v: pd.Series(v).rank().values / len(v)
pool = rkf(sum(w * rkf(Z[f"va_{k}"].astype(np.float64)) for k, w in W0.items()))
zq = norm.ppf((pd.Series(pool).rank().values - 0.5) / n)
ZQ = np.c_[zq, zq ** 2, pool - g(pool).transform("max").values, np.log(g(pool).transform("sum").values)]
Q0 = np.zeros(n)
for f in range(4):
    tr, te = fold != f, fold == f
    Q0[te] = LogisticRegression(C=100, max_iter=500).fit(ZQ[tr], y[tr]).decision_function(ZQ[te])
print(f"pool raw {roc_auc_score(y, pool):.5f} calibrated {roc_auc_score(y, Q0):.5f}; within all {wauc(pool):.5f}")
# repeat = candidate in the event's own history (the row's own event input); cand_top = candidate in the user's top
# pre-C4 exposure group (K20; the audit's definition, same recipe as mg_error_audit.build_cohorts)
hl_ = np.diff(h_off)[ev[::10]]
hidx = np.concatenate([np.arange(h_off[e_], h_off[e_ + 1]) for e_ in ev[::10]])
hkey_ = np.repeat(np.arange(len(hl_)), hl_).astype(np.int64) * NI + h_item[hidx]
isrep = np.isin(np.repeat(np.arange(len(hl_)), 10).astype(np.int64) * NI + vi, hkey_)
UG = np.zeros((NU, 20)); np.add.at(UG, (bu, GR[20][bi]), 1); tot = UG.sum(1)
ctop = (GR[20][vi] == UG.argmax(1)[vu]) & (tot[vu] > 0); offtop = ~ctop
print(f"repeat rows {isrep.mean():.4f}, off-top-group rows {offtop.mean():.4f}")
lp = np.log(p0) - np.log(S0); q = sig(Q0); lq = np.log(q) - np.log(esum(q))
for seg, m in (("repeat", isrep), ("offtop", offtop), ("rep|off", isrep | offtop), ("all", np.ones(n, bool))):
    for w in (0.25, 0.5, 1.0):
        l_ = lp + w * m * (lq - lp); e_ = np.exp(l_); rep(f"mix {seg} w{w}", S0 * e_ / esum(e_))
        if w == 1.0 and seg in ("repeat", "offtop"): rep(f"mix {seg} w1 oproj", oproj(l_))
say("done")
