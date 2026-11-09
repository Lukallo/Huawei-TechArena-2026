# L22 seg20 (user segment x item group lift), scripts_r8/l22.py construction; modes va | d6 | ev (same env for all).
import sys, numpy as np, scipy.sparse as sp
from sklearn.decomposition import NMF
from sklearn.cluster import MiniBatchKMeans
R = "/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/data"
NU, NI, G, K, KS = 54456, 50000, 20, 300, 20
mode = sys.argv[1]; SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0; KS = int(sys.argv[3]) if len(sys.argv) > 3 else 20; G = int(sys.argv[4]) if len(sys.argv) > 4 else 20; SRC = sys.argv[5] if len(sys.argv) > 5 else "imp"
T = np.load(R + "/train.npz")
ets, ev, it, us, yy = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"], T["r_click"].astype(float)
rts = ets[ev]
P = np.load(R + "/r8/pool_r6_rg.npz", allow_pickle=True)
if mode == "d6":
    CUT = 1737849600; ridx = np.load(R + "/r8/d6/box5_d6_rows.npy").astype(np.int64); tu, ti = us[ridx], it[ridx]
elif mode == "va":
    CUT = 1737676800; ridx = P["va_rowidx"]; tu, ti = us[ridx], it[ridx]
else:
    CUT = 1737936000; E = np.load(R + "/eval.npz", allow_pickle=True)
    ix = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}
    perm = np.array([ix[r] for r in P["ev_rowid"].astype(str)])
    tu, ti = E["r_user"][perm], E["r_item"][perm]
pre = rts < CUT
print(mode, "pre rows", pre.sum(), "max pre ts", rts[pre].max(), "target rows", len(tu), flush=True)
M = sp.csr_matrix((np.ones(pre.sum() + len(ti), np.float32), (np.r_[us[pre], tu], np.r_[it[pre], ti])), shape=(NU, NI))
import os
gcache = R + f"/r8/d6/lev2_nmfg_{mode}_s{SEED}_g{G}.npy"
if os.path.exists(gcache): g = np.load(gcache)
else:
    H = NMF(G, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=150, random_state=SEED).fit(M).components_
    g = (H / H.sum(1, keepdims=True)).argmax(0); np.save(gcache, g)
gi = g[it[pre]]
if SRC == "imp": uidx = np.r_[us[pre], tu]; gg = np.r_[g[it[pre]], g[ti]]
else:  # click-based segments: labelled clicks < cut + visible history clicks < cut (warm-up included)
    hm = T["h_ts"] < CUT; hu = np.repeat(T["e_user"], np.diff(T["h_off"]))[hm]; ck = pre & (yy > 0)
    uidx = np.r_[us[ck], hu]; gg = np.r_[g[it[ck]], g[T["h_item"][hm]]]
U = sp.csr_matrix((np.ones(len(uidx), np.float32), (uidx, gg)), shape=(NU, G)).toarray()
U = U / np.maximum(U.sum(1, keepdims=True), 1)
seg = MiniBatchKMeans(KS, random_state=SEED, n_init=3).fit_predict(U)
s_pre = seg[us[pre]]; key2 = s_pre * G + gi
c2 = np.bincount(key2, weights=yy[pre], minlength=KS * G); n2 = np.bincount(key2, minlength=KS * G)
cs = np.bincount(s_pre, weights=yy[pre], minlength=KS) / np.bincount(s_pre, minlength=KS)
cg = np.bincount(gi, weights=yy[pre], minlength=G) / np.bincount(gi, minlength=G); cb = yy[pre].mean()
e = (cs[:, None] * cg[None, :] / cb).ravel()
lf = np.log((c2 + K * e) / (n2 + K)) - np.log(e)
col = lf[seg[tu] * G + g[ti]].astype(np.float32)
out = R + "/r8/d6/lev2_L22_seg20_" + mode + ".npy" if (SEED == 0 and KS == 20 and G == 20 and SRC == "imp") else R + f"/r8/d6/lev2_L22_s{SEED}_k{KS}" + ("" if G == 20 else f"_g{G}") + ("" if SRC == "imp" else "_clk") + "_" + mode + ".npy"
np.save(out, col)
# item-level refinement: segment x item lift, shrunk (K2 = 50) to the segment x group rate; saved next to the main column with suffix _i
rate_sg = (c2 + K * e) / (n2 + K)
k3 = s_pre.astype(np.int64) * NI + it[pre]; u3, inv3 = np.unique(k3, return_inverse=True); c3 = np.bincount(inv3, weights=yy[pre]); n3 = np.bincount(inv3)
pri3 = rate_sg[(u3 // NI) * G + g[u3 % NI]]; l3 = np.log((c3 + 50 * pri3) / (n3 + 50)) - np.log(pri3)
tk = seg[tu].astype(np.int64) * NI + ti; pp = np.clip(np.searchsorted(u3, tk), 0, len(u3) - 1); hit = u3[pp] == tk
np.save(out.replace(".npy", "_i.npy"), np.where(hit, l3[pp], 0.0).astype(np.float32))
f = np.isfinite(col); print("saved", out, "finite", f.mean(), "mean", col[f].mean(), "sd", col[f].std())
if mode == "va":
    old = np.load(R + "/fable_L22_seg20_va.npy"); m = np.isfinite(old) & f
    print("repro corr", np.corrcoef(col[m], old[m])[0, 1])
