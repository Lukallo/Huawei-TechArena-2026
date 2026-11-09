#!/usr/bin/env python3
"""N2 (box5, pre-registered 20:5x): exposure-segment mixture of experts on the K24 v_ cache (val mode, cut C4).
Stage 1  item groups: l22.py verbatim (NMF-20, KL, mu, 150 it, seed 0) on the pre-C4 impressions + the va target rows' impressions.
Stage 2  user profile = decayed (HL 7 d) pre-C4 impression mix over the 20 groups; K = 5 super-segments (MiniBatchKMeans seed 0, n_init 3).
Stage 3  one LightGBM per segment (rows of hard-assigned users) + the CONTROL (all rows), pipeline BAG_CFGS[0], 1500 rounds, seed 1.
Stage 4  soft membership w_k ∝ exp(-d_k^2 / tau), tau = median nearest-centroid d^2 over val users; MoE = sum_k w_k raw_k. Kill test 1.
"""
import os, sys, json, time, multiprocessing as mp
import numpy as np, scipy.sparse as sp, pandas as pd
W = "box/work/n2"; os.makedirs(W, exist_ok=True); t0 = time.time()
say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
NU, NI, G, KS, HL = 54456, 50000, 20, 5, 7.0; C4 = 1737676800; DAY = 86400.
T = np.load("data/train.npz"); ets, ev, it, us = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"]; rts = ets[ev]
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; y = Z["y_va"].astype(int)
K = "box/work/k24/"; Rtr = np.load(K + "v_Rtr.npy"); Rva = np.load(K + "v_Rva.npy")
# ---- stage 1: NMF groups (l22.py construction) ----
gf = f"{W}/nmfg_va_s0_g20.npy"
if not os.path.exists(gf):
    from sklearn.decomposition import NMF
    pre = rts < C4; tu, ti = us[vri], it[vri]
    M = sp.csr_matrix((np.ones(pre.sum() + len(ti), np.float32), (np.r_[us[pre], tu], np.r_[it[pre], ti])), shape=(NU, NI))
    H = NMF(G, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=150, random_state=0).fit(M).components_
    np.save(gf, (H / H.sum(1, keepdims=True)).argmax(0)); say("NMF groups built")
g = np.load(gf); say("group sizes", np.bincount(g, minlength=G).tolist())
# ---- stage 2: user exposure profile + 5 super-segments ----
from sklearn.cluster import MiniBatchKMeans
pre = rts < C4; pu, pi, pt = us[pre], it[pre], rts[pre]
Uc = np.asarray(sp.csr_matrix((0.5 ** ((C4 - pt) / (HL * DAY)), (pu, g[pi])), shape=(NU, G)).todense())
has = Uc.sum(1) > 0; Un = np.zeros_like(Uc); Un[has] = Uc[has] / Uc[has].sum(1, keepdims=True)
km = MiniBatchKMeans(KS, random_state=0, n_init=3).fit(Un[has]); seg = np.full(NU, -1); seg[has] = km.labels_
D2 = ((Un[:, None, :] - km.cluster_centers_[None]) ** 2).sum(-1)          # NU x KS
uva = us[Rva]; tau = float(np.median(D2[np.unique(uva[has[uva]])].min(1)))
Wm = np.exp(-(D2 - D2.min(1, keepdims=True)) / tau); Wm /= Wm.sum(1, keepdims=True); Wm[~has] = 1.0 / KS
utr = us[Rtr]; assert has[utr].all(), "a train user without pre-C4 exposure"
say(f"segments: users {np.bincount(seg[has], minlength=KS).tolist()}, train rows {np.bincount(seg[utr], minlength=KS).tolist()}, tau {tau:.4f}, "
    f"val users w/o exposure {(~has[np.unique(uva)]).mean():.4f}, mean max w (val rows) {Wm[uva].max(1).mean():.3f}")
# ---- stage 3: experts + control ----
CFG = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, seed=1,
           num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03)
def fit(k):
    import lightgbm as lgb
    out = f"{W}/raw_{'ctl' if k < 0 else f'e{k}'}.npy"
    if os.path.exists(out): return out
    X = np.load(K + "v_Xtr.npy", mmap_mode="r"); ytr = np.load(K + "v_ytr.npy"); idx = np.arange(len(ytr)) if k < 0 else np.flatnonzero(seg[utr] == k)
    prm = dict(CFG, num_threads=int(os.environ.get("NT", 16)))
    m = lgb.train(prm, lgb.Dataset(np.ascontiguousarray(X[idx]), ytr[idx], free_raw_data=True), 1500)
    np.save(out, m.predict(np.load(K + "v_Xva.npy", mmap_mode="r"), raw_score=True)); return out
if __name__ == "__main__":
    with mp.get_context("fork").Pool(KS + 1) as P: P.map(fit, [-1] + list(range(KS)))
    say("models done")
    from sklearn.metrics import roc_auc_score as AUC
    pos = pd.Series(np.arange(len(Rva)), index=Rva).loc[vri].values
    ctl = np.load(f"{W}/raw_ctl.npy")[pos]; E_ = np.column_stack([np.load(f"{W}/raw_e{k}.npy") for k in range(KS)])[pos]
    wv = Wm[us[vri]]; moe = (wv * E_).sum(1); hard = E_[np.arange(len(vri)), np.where(seg[us[vri]] >= 0, seg[us[vri]], 0)]
    np.save(f"{W}/box5_n2_moe_va_pool.npy", moe.astype(np.float64)); np.save(f"{W}/box5_n2_ctl_va_pool.npy", ctl.astype(np.float64))
    E = len(y) // 10; rng = np.random.default_rng(0); halves = []
    for _ in range(2): h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
    def boot(a, b, n=300, seed=1):
        rb = np.random.default_rng(seed); r10 = np.arange(10); ei = np.arange(E)
        bs = np.array([(lambda i: AUC(y[i], a[i]) - AUC(y[i], b[i]))((e[:, None] * 10 + r10).ravel()) for e in (ei[rb.integers(0, E, E)] for _ in range(n))])
        return (bs > 0).mean(), np.percentile(bs, 10)
    for name, s in (("MoE (soft, PRIMARY)", moe), ("hard routing (record)", hard)):
        d = AUC(y, s) - AUC(y, ctl); hv = [AUC(y[h], s[h]) - AUC(y[h], ctl[h]) for h in halves]; Pb, q = boot(s, ctl)
        say(f"{name}: val AUC {AUC(y, s):.6f} vs control {AUC(y, ctl):.6f} -> {d:+.6f} | halves [{' '.join(f'{x:+.6f}' for x in hv)}] | boot P {Pb:.3f} p10 {q:+.6f}")
    sv = seg[us[vri]]
    for k in range(KS):
        m = sv == k; say(f"  segment {k}: val rows {m.sum():,}, expert {AUC(y[m], E_[m, k]):.5f} vs control {AUC(y[m], ctl[m]):.5f}")
