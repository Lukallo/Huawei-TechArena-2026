"""box4 pre-test (laptop 2 Nov, ChatGPT #2 + Perplexity refinements): mixed-membership exposure models vs r5b_expo ex_cos.

Day-4 cutoff C4, pool val rows (adx/pool_rg/pool_r6_rg.npz va_rowidx: 47,909 first events, 30,145 clicked). Label-free
inputs exactly as r5b_expo: base impressions = train rows with e_ts < C4, plus each scored event's own slate.
Arms (each an exposure-compatibility score per candidate; judged by within-event AUC on clicked events, as Adarsh's 0.5585):
  ex_cos      r5b_expo.exposure_feats (baseline, recomputed here on identical rows)
  lda_*       sklearn LDA K topics on the user x item impression-count matrix: theta_u (doc-topic), phi_ki (topic-word)
              q = sum_k theta_uk phi_ki; also log q - log p_i (lift over popularity), max responsibility, entropy
  spec_*      item x item within-slate co-occurrence (degree-normalised), truncated SVD, k-means K groups g(i);
              user share s_u,g(i) of base+own impressions, and lift s_u,g / global share of g
Diagnostic: mean max-group share inside a slate (1.0 = each slate drawn from one group; ~mixture otherwise).
  python box/box4_mixexpo.py [K=20]
"""
import os, sys, time
import numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import rankdata
sys.path.insert(0, os.getcwd())
from r5b_expo import exposure_feats

K = int(os.environ.get("K", 20)); NT = int(os.environ.get("NT", 32)); NU, NI = 54456, 50000
C4 = 1737331200 + 4 * 86400; t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item, e_ts, r_click = (T[k] for k in ("r_ev", "r_user", "r_item", "e_ts", "r_click"))
base = e_ts[r_ev] < C4; bu, bi = r_user[base].astype(np.int64), r_item[base].astype(np.int64)
vri = Z["va_rowidx"]; o = np.lexsort((vri, r_ev[vri])); rows = vri[o]
ev = r_ev[rows]; assert (np.bincount(np.unique(ev, return_inverse=True)[1]) == 10).all() and (e_ts[ev] >= C4).all()
tu, ti, y = r_user[rows].astype(np.int64), r_item[rows].astype(np.int64), r_click[rows].astype(np.int8)
E = len(rows) // 10; assert len(np.unique(tu.reshape(E, 10)[:, 0])) == E, "one event per user expected"
log(f"base impressions {base.sum():,}, scored rows {len(rows):,} ({E:,} events, {int(y.sum()):,} clicks)")

def within(s):
    S = s.reshape(E, 10); Y = y.reshape(E, 10); c = Y.sum(1) > 0
    r = np.apply_along_axis(rankdata, 1, S[c]); return float((((r * Y[c]).sum(1)) - 1).mean() / 9)

res = {}
F = exposure_feats(bu, bi, tu, ti, np.ones(len(tu), bool))
for k in ("ex_cos", "ex1_17", "ex1_5"): res[k] = within(F[k])
log("r5b_expo:", {k: round(v, 4) for k, v in res.items()})

# user x item impression counts (base + own slate)
su, si = np.r_[bu, tu], np.r_[bi, ti]
M = sp.csr_matrix((np.ones(len(su), np.float32), (su, si)), shape=(NU, NI)); M.sum_duplicates()
pop = np.asarray(M.sum(0)).ravel() + 1; pop = pop / pop.sum()

# ---- (B) spectral groups from within-slate co-occurrence
bev = r_ev[base]; ob = np.argsort(bev, kind="stable"); sl_items = bi[ob].reshape(-1, 10)
sl_all = np.r_[sl_items, ti.reshape(E, 10)]; ns = len(sl_all)
S = sp.csr_matrix((np.ones(ns * 10, np.float32), (np.repeat(np.arange(ns), 10), sl_all.ravel())), shape=(ns, NI))
C = (S.T @ S).tocsr(); C.setdiag(0); C.eliminate_zeros(); d = np.asarray(C.sum(1)).ravel() + 1
Cn = sp.diags(1 / np.sqrt(d)) @ C @ sp.diags(1 / np.sqrt(d))
_, sv, Vt = svds(Cn.astype(np.float64), k=K + 4, random_state=0); oo = np.argsort(-sv)
Xe = Vt[oo].T * sv[oo]; Xe = Xe / (np.linalg.norm(Xe, axis=1, keepdims=True) + 1e-9)
log(f"co-occurrence {C.nnz:,} nnz, top singular values {np.round(sv[oo][:8], 3)}")
from sklearn.cluster import KMeans
g = KMeans(K, n_init=4, random_state=0).fit_predict(Xe)
gs = np.bincount(g, minlength=K); log(f"spectral group sizes {np.sort(gs)[::-1]}")
mx = np.array([np.bincount(row, minlength=K).max() for row in g[sl_items[:200000]]]) / 10
log(f"DIAG slate composition: mean max-group share {mx.mean():.3f} (quantiles {np.percentile(mx,[10,50,90])}); "
    f"single-group slates {np.mean(mx == 1):.3f}")
U = np.zeros((NU, K)); np.add.at(U, (su, g[si]), 1); Us = U / np.maximum(U.sum(1, keepdims=True), 1)
gshare = U.sum(0) / U.sum()
res["spec_share"] = within(Us[tu, g[ti]]); res["spec_lift"] = within(Us[tu, g[ti]] / gshare[g[ti]])
log("spectral:", res["spec_share"], res["spec_lift"])

# ---- (A) LDA on user x item counts
from sklearn.decomposition import LatentDirichletAllocation
lda = LatentDirichletAllocation(K, learning_method="online", batch_size=2048, max_iter=int(os.environ.get("LDA_IT", 8)),
                                n_jobs=NT, random_state=0, evaluate_every=-1)
th = lda.fit_transform(M); th = th / th.sum(1, keepdims=True)
ph = lda.components_ / lda.components_.sum(1, keepdims=True)                    # (K, NI) p(item | topic)
q = np.einsum("nk,nk->n", th[tu], ph[:, ti].T)
R = th[tu] * ph[:, ti].T; R = R / R.sum(1, keepdims=True)
res["lda_q"] = within(q); res["lda_lift"] = within(np.log(q) - np.log(pop[ti]))
res["lda_maxr"] = within(R.max(1)); res["lda_negH"] = within((R * np.log(R + 1e-12)).sum(1))
log("LDA:", {k: round(v, 4) for k, v in res.items() if k.startswith("lda")})
# agreement of LDA topics with spectral groups (NMI): is there one group structure?
from sklearn.metrics import normalized_mutual_info_score as nmi
log(f"NMI(argmax_k phi_ki, spectral g) {nmi(ph.argmax(0), g):.3f}")
print("RESULT within-AUC (clicked val events):", {k: round(v, 4) for k, v in sorted(res.items(), key=lambda kv: -kv[1])})
