# User propensity drift / staleness, group-level trends, L22 x activity. mode va|d6|ev. Labels+impressions < cut.
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from common import *
mode = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__))
D, tg = load(mode); cut = D["cut"]; G = 20; day = 86400.
g = np.load(R + f"data/r8/d6/lev2_nmfg_{mode}_s0_g20.npy")
pre = D["pre"]; pu, pi, pt, py = D["r_user"][pre], D["r_item"][pre], D["rts"][pre], D["y"][pre]
tu, ti, tts, tev = tg["u"], tg["i"], tg["ts"], tg["ev"]; gT = g[ti]
# event-level any-click per pre-cut event
pev = D["r_ev"][pre]; ue, inv = np.unique(pev, return_inverse=True); anyc = np.bincount(inv, weights=py) > 0
eu, ets = D["e_user"][ue], D["e_ts"][ue]
out = {}
m0 = anyc.mean(); a = 5.
wd = 0.5 ** ((cut - ets) / day)
ra = (np.bincount(eu, weights=anyc, minlength=NU) + a * m0) / (np.bincount(eu, minlength=NU) + a)
rr = (np.bincount(eu, weights=anyc * wd, minlength=NU) + a * m0) / (np.bincount(eu, weights=wd, minlength=NU) + a)
lg = lambda p: np.log(p / (1 - p))
out["u_rdrift"] = (lg(rr) - lg(ra))[tu]
ne = np.bincount(eu, minlength=NU); n24 = np.bincount(eu[ets >= cut - day], minlength=NU)
out["u_n24share"] = ((n24 + 0.5) / (ne + 2))[tu]
last = np.full(NU, cut - 7 * day, float); np.maximum.at(last, eu, ets.astype(float))
out["u_gap"] = np.log1p((cut - last[tu]) / 3600.)
# group CTR trend (last day vs whole window) and impression-share trend
gp = g[pi]; rec = pt >= cut - day
ctr = lambda m: (np.bincount(gp[m], weights=py[m], minlength=G) + 200 * py[m].mean()) / (np.bincount(gp[m], minlength=G) + 200)
out["g_ctrtrend"] = (np.log(ctr(rec)) - np.log(ctr(np.ones(len(py), bool))))[gT]
sh = lambda m: np.bincount(gp[m], minlength=G) / m.sum()
out["g_imptrend"] = (np.log(sh(rec)) - np.log(sh(np.ones(len(py), bool))))[gT]
# L22 x activity (activity = #events < cut)
L = np.load(R + {"va": "data/fable_L22_seg20_va.npy", "d6": "data/r8/d6/lev2_L22_seg20_d6.npy", "ev": "data/fable_L22_seg20_ev_poolorder.npy"}[mode]).astype(float)
L = (L + 0.03125) / 0.28635; act = ne[tu]
out["L22_x_lact"] = L * np.log1p(act) / 2.5
out["L22_heavy13"] = L * (act >= 13)
out["L22_light"] = L * (act < 13)
for k, v in out.items(): v = np.asarray(v, np.float32); out[k] = v; print(k, "finite", np.isfinite(v).mean(), "sd", np.nanstd(v), flush=True)
np.savez(os.path.join(H, f"f2_{mode}.npz"), **out)
