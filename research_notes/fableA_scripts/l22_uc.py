# Arm C (tyler): hierarchical USER x item-group CTR lift relative to the user's segment x group rate (L22's table as the prior).
# Same construction as the zip's l22.py (SRC=imp) up to rate_sg; then per user u, group g over PRE-cut rows (labels < cut):
#   lift_ug = log((c_ug + K2 * rate_sg[seg_u, g]) / (n_ug + K2)) - log(rate_sg[seg_u, g]);  column = lift_ug[u_row, g[item_row]]; 0 if the user has no pre-cut rows.
# usage: python l22_uc.py mode SEED K2   (G=20, KS=20, uses the cached NMF groups lev2_nmfg_{mode}_s{SEED}_g20.npy from the l22 build)
import sys, os, numpy as np, scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
R = "dl/data/data"; NU, NI, G, K, KS = 54456, 50000, 20, 300, 20
mode = sys.argv[1]; SEED = int(sys.argv[2]); K2 = float(sys.argv[3])
T = np.load(R + "/train.npz"); ets, ev, it, us, yy = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"], T["r_click"].astype(float); rts = ets[ev]
P = np.load("dl/box_pool.npz", allow_pickle=True)
if mode == "d6": CUT = 1737849600; ridx = np.load("dl/box5_d6_rows.npy").astype(np.int64); tu, ti = us[ridx], it[ridx]
elif mode == "va": CUT = 1737676800; ridx = P["va_rowidx"]; tu, ti = us[ridx], it[ridx]
else:
    CUT = 1737936000; E = np.load(R + "/eval.npz", allow_pickle=True); ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}
    perm = np.array([ix[r] for r in P["ev_rowid"].astype(str)]); tu, ti = E["r_user"][perm], E["r_item"][perm]
pre = rts < CUT; assert rts[pre].max() < CUT
g = np.load(f"dl/l22out/lev2_nmfg_{mode}_s{SEED}_g{G}.npy"); gi = g[it[pre]]
uidx = np.r_[us[pre], tu]; gg = np.r_[g[it[pre]], g[ti]]
U = sp.csr_matrix((np.ones(len(uidx), np.float32), (uidx, gg)), shape=(NU, G)).toarray(); U = U / np.maximum(U.sum(1, keepdims=True), 1)
seg = MiniBatchKMeans(KS, random_state=SEED, n_init=3).fit_predict(U)
s_pre = seg[us[pre]]; key2 = s_pre * G + gi
c2 = np.bincount(key2, weights=yy[pre], minlength=KS * G); n2 = np.bincount(key2, minlength=KS * G)
cs = np.bincount(s_pre, weights=yy[pre], minlength=KS) / np.maximum(np.bincount(s_pre, minlength=KS), 1)
cg = np.bincount(gi, weights=yy[pre], minlength=G) / np.bincount(gi, minlength=G); cb = yy[pre].mean()
e = np.maximum((cs[:, None] * cg[None, :] / cb).ravel(), 1e-6); rate_sg = (c2 + K * e) / (n2 + K)
# user x group
ku = us[pre].astype(np.int64) * G + gi; cu = np.bincount(ku, weights=yy[pre], minlength=NU * G); nu = np.bincount(ku, minlength=NU * G)
prior = rate_sg[np.repeat(seg, G) * G + np.tile(np.arange(G), NU)]
lift = np.log((cu + K2 * prior) / (nu + K2)) - np.log(prior)
col = lift[tu.astype(np.int64) * G + g[ti]].astype(np.float32)
has = np.bincount(us[pre], minlength=NU) > 0; col[~has[tu]] = 0.0
out = f"dl/l22out/lev2_UC_s{SEED}_k{int(K2)}_{mode}.npy"; np.save(out, col)
print("saved", out, "rows", len(col), "users with pre rows", has[tu].mean().round(4), "nonzero", np.mean(col != 0).round(4), "mean", col.mean().round(5), "sd", col.std().round(5), "corr with L22 col", np.corrcoef(col, np.log(rate_sg / e)[seg[tu] * G + g[ti]])[0, 1].round(3), flush=True)
