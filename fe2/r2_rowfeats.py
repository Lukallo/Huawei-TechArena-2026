"""Row-level label-free/pre-cutoff features for va, d6, ev (ev in pool ev_rowid order). Saves fe2/r2_rows_{set}.npz"""
import numpy as np
t = dict(np.load("data/train.npz")); e = dict(np.load("data/eval.npz")); z = np.load("data/r8/pool_r6_rg.npz"); F = np.load("fe2/r2_feats.npz")
T0 = int(t["e_ts"].min()); D = 86400; rev = t["r_ev"]; rts = t["e_ts"][rev]; it = t["r_item"]; y = t["r_click"].astype(float)
nit = int(max(it.max(), e["r_item"].max())) + 1; nus = int(max(t["r_user"].max(), e["r_user"].max())) + 1
evclk = np.bincount(rev, weights=y, minlength=len(t["e_ts"]))
def build(n, cut, users, items, ev_ts, evk):
    C = T0 + cut * D; m = rts < C; m24 = m & (rts >= C - D)
    imp = np.bincount(it[m], minlength=nit); clk = np.bincount(it[m], weights=y[m], minlength=nit)
    i24 = np.bincount(it[m24], minlength=nit); c24 = np.bincount(it[m24], weights=y[m24], minlength=nit)
    lc = np.full(nit, T0 - 7 * D, float); mm = m & (y > 0); np.maximum.at(lc, it[mm], rts[mm])
    em = t["e_ts"] < C; ue = np.bincount(t["e_user"][em], minlength=nus); uc = np.bincount(t["e_user"][em], weights=evclk[em], minlength=nus)
    g = F[f"{n}_"+"gap"][evk]
    X = dict(gap=g, lev=np.nan_to_num(F[f"{n}_d_last_ev"][evk], nan=9), lclk=np.nan_to_num(F[f"{n}_d_last_clk"][evk], nan=9),
             lnp=np.log1p(F[f"{n}_nprior"][evk]), nh=F[f"{n}_nhist"][evk], hour=F[f"{n}_hour"][evk],
             urate=(uc[users] + 0.6) / (ue[users] + 1), ipop=np.log1p(imp[items]), ictr=(clk[items] + 1.2) / (imp[items] + 20),
             ipop24=np.log1p(i24[items]), ictr24=(c24[items] + .6) / (i24[items] + 10), ilastclk=(C - lc[items]) / D)
    for k in ("uiimp", "uiclk", "uilast"): X[k] = np.load(f"fe2/cols/{k}_{n}.npy")
    # within-slate relative item popularity / ctr
    np.savez(f"fe2/r2_rows_{n}.npz", **{k: np.asarray(v, np.float32) for k, v in X.items()})
for n, rows, cut in (("va", z["va_rowidx"], 4), ("d6", np.load("data/r8/d6/box5_d6_rows.npy"), 6)):
    evk = np.searchsorted(F[f"{n}_evs"], rev[rows]); build(n, cut, t["r_user"][rows], it[rows], None, evk)
pos = np.searchsorted(np.sort(e["r_rowid"]), z["ev_rowid"]); oe = np.argsort(e["r_rowid"])[pos]
build("ev", 7, e["r_user"][oe], e["r_item"][oe], None, e["r_ev"][oe])
print("ok")
