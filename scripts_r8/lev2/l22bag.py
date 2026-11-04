# L22 bag: mean of z-scored L22 columns over NMF seeds {0,1,2} (cached groups) x k-means seeds x segment counts.
# Same construction as l22.py otherwise (labels < cut; impressions < cut + target slates for groups and segments).
import sys, numpy as np, scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
R = "C:/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026/data"; NU, NI, G, K = 54456, 50000, 20, 300
mode = sys.argv[1]; KSL = [int(x) for x in sys.argv[2].split(",")]; KM = int(sys.argv[3]); tag = sys.argv[4]
T = np.load(R + "/train.npz"); ets, ev, it, us, yy = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"], T["r_click"].astype(float); rts = ets[ev]
P = np.load(R + "/r8/pool_r6_rg.npz", allow_pickle=True)
if mode == "d6": CUT = 1737849600; ridx = np.load(R + "/r8/d6/box5_d6_rows.npy").astype(np.int64); tu, ti = us[ridx], it[ridx]
elif mode == "va": CUT = 1737676800; ridx = P["va_rowidx"]; tu, ti = us[ridx], it[ridx]
else:
    CUT = 1737936000; E = np.load(R + "/eval.npz", allow_pickle=True); ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}
    perm = np.array([ix[r] for r in P["ev_rowid"].astype(str)]); tu, ti = E["r_user"][perm], E["r_item"][perm]
pre = rts < CUT; y = yy[pre]; cb = y.mean(); cols = []
for ns in (0, 1, 2):
    g = np.load(R + f"/r8/d6/lev2_nmfg_{mode}_s{ns}_g{G}.npy"); gi = g[it[pre]]
    uidx = np.r_[us[pre], tu]; gg = np.r_[gi, g[ti]]
    U = sp.csr_matrix((np.ones(len(uidx), np.float32), (uidx, gg)), shape=(NU, G)).toarray(); U = U / np.maximum(U.sum(1, keepdims=True), 1)
    cg = np.bincount(gi, weights=y, minlength=G) / np.bincount(gi, minlength=G)
    for KS in KSL:
        for km in range(KM):
            seg = MiniBatchKMeans(KS, random_state=100 * ns + km, n_init=3).fit_predict(U); s_pre = seg[us[pre]]
            cs = np.bincount(s_pre, weights=y, minlength=KS) / np.maximum(np.bincount(s_pre, minlength=KS), 1)
            key = s_pre * G + gi; c2 = np.bincount(key, weights=y, minlength=KS * G); n2 = np.bincount(key, minlength=KS * G)
            e = np.clip((cs[:, None] * cg[None, :] / cb).ravel(), 1e-4, 1); lf = np.log((c2 + K * e) / (n2 + K)) - np.log(e)
            c = lf[seg[tu] * G + g[ti]]; cols.append((c - c.mean()) / c.std())
    print(mode, "nmf seed", ns, "done", len(cols), flush=True)
Z = np.array(cols); b = Z.mean(0)
print(mode, "n", len(cols), "mean pairwise corr", np.corrcoef(Z[:: max(1, len(cols) // 10)]).mean().round(3), "bag sd", b.std())
np.save(R + f"/r8/d6/lev2_{tag}_{mode}.npy", b.astype(np.float32))
