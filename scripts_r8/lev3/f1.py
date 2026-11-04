# Long-history columns (drift / satiation / personal group lift). mode va|d6|ev. Labels+impressions < cut, own slate.
import sys, os, numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
from sklearn.cluster import MiniBatchKMeans
mode = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__))
D, tg = load(mode); cut = D["cut"]; G = 20
g = np.load(R + f"data/r8/d6/lev2_nmfg_{mode}_s0_g20.npy")
pre = D["pre"]; pu, pi, pt, py = D["r_user"][pre], D["r_item"][pre], D["rts"][pre], D["y"][pre]
tu, ti, tts, tev = tg["u"], tg["i"], tg["ts"], tg["ev"]
# click set: unique history clicks < cut  U  labelled clicks < cut
hu = np.repeat(D["e_user"], np.diff(D["h_off"])); hm = D["h_ts"] < cut
key = lambda u, i, t: u.astype(np.int64) * 10**14 + i.astype(np.int64) * 10**9 + (t - 1736000000).astype(np.int64)
ck = np.unique(np.r_[key(hu[hm], D["h_item"][hm], D["h_ts"][hm]), key(pu[py > 0], pi[py > 0], pt[py > 0])])
cu = (ck // 10**14).astype(np.int64); ci = ((ck // 10**9) % 10**5).astype(np.int64); ct = ck % 10**9 + 1736000000
print(mode, "pre rows", pre.sum(), "clicks", len(ck), flush=True)
day = 86400.
def ug(u, gg, w):  # user x group weighted counts (dense NU x G)
    return np.asarray(sp.csr_matrix((w.astype(np.float64), (u, gg)), shape=(NU, G)).todense())
out = {}
gT = g[ti]
def share(M, a=2.0):
    p0 = M.sum(0) / M.sum(); return (M + a * p0) / (M.sum(1, keepdims=True) + a)
# impressions: all-time vs recent (half-life 12h) group shares
Ia = ug(pu, g[pi], np.ones(len(pu))); Ir = ug(pu, g[pi], 0.5 ** ((cut - pt) / (0.5 * day)))
Sa, Sr = share(Ia), share(Ir, 1.0)
out["drift_imp"] = np.log(Sr[tu, gT]) - np.log(Sa[tu, gT])
# clicks: all-time (incl. warm-up) vs recent (half-life 1d)
Ca = ug(cu, g[ci], np.ones(len(cu))); Cr = ug(cu, g[ci], 0.5 ** ((cut - ct) / day))
SCa, SCr = share(Ca), share(Cr, 1.0)
out["clk_long"] = np.log(SCa[tu, gT])
out["drift_clk"] = np.log(SCr[tu, gT]) - np.log(SCa[tu, gT])
# old taste: clicks older than 2 days before cut vs last 2 days
old = ct < cut - 2 * day; Co = ug(cu[old], g[ci[old]], np.ones(old.sum())); Cn = ug(cu[~old], g[ci[~old]], np.ones((~old).sum()))
out["drift_clk2"] = np.log(share(Cn)[tu, gT]) - np.log(share(Co)[tu, gT])
# satiation: decayed (hl 6h) group impressions without click, relative to the user's decayed total
Iz = ug(pu[py == 0], g[pi[py == 0]], 0.5 ** ((cut - pt[py == 0]) / (0.25 * day)))
out["sat_grp"] = np.log1p(Iz[tu, gT]) - np.log1p(Iz.sum(1)[tu]) * 0.5
# personal user x group lift (decayed hl 2d labels), shrunk to segment x group rate (L22 segments, seed 0)
U = ug(np.r_[pu, tu], np.r_[g[pi], gT], np.ones(len(pu) + len(tu))); U = U / np.maximum(U.sum(1, keepdims=True), 1)
seg = MiniBatchKMeans(20, random_state=0, n_init=3).fit_predict(U)
wd = 0.5 ** ((cut - pt) / (2 * day))
key2 = seg[pu] * G + g[pi]
sgc = np.bincount(key2, weights=py * wd, minlength=400); sgn = np.bincount(key2, weights=wd, minlength=400)
rsg = (sgc + 100 * py.mean()) / (sgn + 100)
uc, un = ug(pu, g[pi], py * wd), ug(pu, g[pi], wd)
# user-level offset: user's decayed CTR vs segment-expected CTR over all groups
exp_u = (un * rsg.reshape(20, G)[seg]).sum(1)
ulev = (uc.sum(1) + 20 * exp_u / np.maximum(un.sum(1), 1e-9) * 1) / (un.sum(1) + 20) / np.maximum(exp_u / np.maximum(un.sum(1), 1e-9), 1e-6)
pr = rsg.reshape(20, G)[seg]  # NU x G prior
lift = np.log((uc + 30 * pr) / (un + 30)) - np.log(pr)
out["ug_lift_d"] = lift[tu, gT] - np.log(np.maximum(ulev[tu], 1e-6))
# recent-labels L22: segment x group lift on last 2 days only vs whole window
rec = pt >= cut - 2 * day
def l22(m, K=300):
    k = key2[m]; c2 = np.bincount(k, weights=py[m], minlength=400); n2 = np.bincount(k, minlength=400)
    cs = np.bincount(seg[pu[m]], weights=py[m], minlength=20) / np.maximum(np.bincount(seg[pu[m]], minlength=20), 1)
    cg = np.bincount(g[pi[m]], weights=py[m], minlength=G) / np.maximum(np.bincount(g[pi[m]], minlength=G), 1); cb = py[m].mean()
    e = (cs[:, None] * cg[None, :] / cb).ravel(); return np.log((c2 + K * e) / (n2 + K)) - np.log(e)
Lr, La = l22(rec), l22(np.ones(len(py), bool)); kt = seg[tu] * G + gT
out["l22_rec"] = Lr[kt]; out["l22_trend"] = Lr[kt] - La[kt]
for k, v in out.items(): v = np.asarray(v, np.float32); out[k] = v; print(k, "finite", np.isfinite(v).mean(), "sd", np.nanstd(v), flush=True)
np.savez(os.path.join(H, f"f1_{mode}.npz"), **out)
