#!/usr/bin/env python3
"""box1 R162 = R160 rule on time-of-day / weekend x taste & stat interactions (hour sin/cos of UTC event time; no weekend flag: d6 is a single day). Based on: box1 R160 TWO-PERIOD GRID (pre-registered 04:2x UTC, MESSAGES.md). Pairs + squares of 15 drift-safe features on the CLEAN pool, arms
W (within-event demeaned) / E (event mean), built at C4 on the pool val rows (residualised on P5's offsets f24 / R102 / r95 / W6b: W on
within parts, E on event means + 1) and at C6 on box5_d6_rows (unresidualised). Each column = ADD with g per train half:
  VAL base = P5 + 0.0375 z(gA5c_dm) + 0.0175 z(t_b14_max) + 0.0125 i_limp + 0.0175 anti10c - 0.0125 z(cdm)   (P7-approx)
  D6  base = probit-rank(box5_d6_base) + in-sample g's for gA5c_dm_d6, anti10c_d6, i_limp_d6
PASS (fixed before looking): val rep0 both halves > 0 AND val rep1 both halves > 0 AND val confirm-boot P >= 0.85 AND d6 4-half mean > 0,
>= 3/4 halves > 0, and the same g sign as val (median of the 4 val g's).   python box/box1_r162_twoperiod.py [NPROC]
"""
import os, sys, itertools, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
NI = 50000; T0, DAY = 1737331200, 86400; C4, C6 = T0 + 4 * DAY, T0 + 6 * DAY; W = "box/work/combo13"; OUT = "box/work/r162"; os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64); rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); zs = lambda x: (x - x.mean()) / (x.std() + 1e-12)
NU = int(max(eu.max(), r_u.max())) + 1; hl = np.diff(T["h_off"]); hev = np.repeat(np.arange(len(hl)), hl); off = T["h_off"]; hitem = T["h_item"].astype(np.int64)
o_ = np.argsort(r_ev, kind="stable"); hc_ev = r_c[o_].reshape(-1, 10).max(1)
Zp = np.load("adx/pool_rg/pool_r6_rg.npz"); VA_ROWS = Zp["va_rowidx"]; yv = Zp["y_va"].astype(int)
D6_ROWS = np.load(f"{W}/box5_d6_rows.npy").astype(np.int64); yd = np.load(f"{W}/box5_d6_y.npy").ravel().astype(int)
VEC = {C4: ("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy", "box/work/k24/sphfit_c1737676800_k24_lw.npy"), C6: ("box/work/r25/sphfit_c1737849600_k24_r25gb1.npy", "box/work/k24/sphfit_c1737849600_k24_lw.npy")}
jb = np.load("box/work/wolfin/up/wolfin_joint_b14_c4.npz"); Ub, Vb = jb["U"].astype(np.float64), unit(jb["V"].astype(np.float64))
def side(cut, rows):
    u, i, ev = r_u[rows], r_i[rows], r_ev[rows]; te = ets[ev]; pre = rt < cut; cl = pre & (r_c == 1)
    sc = np.zeros(len(ets), bool); sc[ev] = True; kp = ((ets[hev] < cut) | sc[hev]) & (T["h_ts"] < cut)
    key = np.unique(np.stack([np.r_[eu[hev][kp], r_u[cl]], np.r_[hitem[kp], r_i[cl]], np.r_[T["h_ts"][kp], rt[cl]].astype(np.int64)], 1), axis=0)
    cu, ci, ct = key[:, 0], key[:, 1], key[:, 2]
    V = unit(np.load(VEC[cut][0]).astype(np.float64)); Vs = unit(np.load(VEC[cut][1]).astype(np.float64))
    def roc(Vm, w=None):
        S = np.zeros((NU, Vm.shape[1])); np.add.at(S, cu, Vm[ci] * (1.0 if w is None else w[:, None])); return unit(S)
    F = {"taste_r25": (roc(V)[u] * V[i]).sum(1), "taste_b14": (Ub[u] * Vb[i]).sum(1), "taste_sph": (roc(Vs)[u] * Vs[i]).sum(1),
         "taste_anti": (roc(V, np.exp(np.minimum((cut - ct) / (10 * 86400.0), 30)))[u] * V[i]).sum(1)}
    imp = np.bincount(r_i[pre], minlength=NI).astype(float); clk = np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=NI)
    F["i_lclk"] = np.log1p(clk)[i]; F["i_limp"] = np.log1p(imp)[i]; F["i_ctr"] = ((clk + 0.063 * 50) / (imp + 50))[i]
    lastic = np.full(NI, -1, np.int64); np.maximum.at(lastic, r_i[cl], rt[cl]); F["i_lastclk"] = np.where(lastic[i] > 0, np.log1p((cut - lastic[i]) / 3600), np.log1p(1000))
    pe = ets < cut; nev = np.bincount(eu[pe], minlength=NU).astype(float); F["u_lev"] = np.log1p(nev)[u]
    F["u_lclk"] = np.log1p(np.bincount(cu, minlength=NU))[u]
    hcn = np.bincount(eu[pe], weights=hc_ev[pe].astype(float), minlength=NU); F["u_hc"] = ((hcn + 0.63 * 9) / (nev + 9))[u]
    lastev = np.full(NU, -1, np.int64); np.maximum.at(lastev, eu[pe], ets[pe]); F["u_hlastev"] = np.where(lastev[u] > 0, np.log1p((cut - lastev[u]) / 3600), np.log1p(1000))
    lastc = np.full(NU, -1, np.int64); np.maximum.at(lastc, cu, ct); F["u_hlastclk"] = np.where(lastc[u] > 0, np.log1p((cut - lastc[u]) / 3600), np.log1p(1000))
    F["h_len"] = np.log1p(hl[ev].astype(float))
    rep = np.zeros(len(rows))
    for k in range(0, len(rows), 10):
        e = ev[k]; rep[k:k + 10] = np.isin(i[k:k + 10], hitem[off[e]:off[e + 1]])
    F["rep"] = rep
    F["u_warm"] = (np.bincount(cu[ct < T0], minlength=NU) / np.maximum(np.bincount(cu, minlength=NU), 1))[u]
    return {k: zs(v.astype(float)) for k, v in F.items()}
cache = "box/work/r160/feats.npz"
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True); FV, FD = z["FV"].item(), z["FD"].item()
else:
    FV = side(C4, VA_ROWS); FD = side(C6, D6_ROWS); np.savez(cache, FV=FV, FD=FD)
for F_, rows in ((FV, VA_ROWS), (FD, D6_ROWS)):
    te_ = ets[r_ev[rows]]; hr = (te_ % 86400) / 3600.0; dow = ((te_ // 86400) + 4) % 7
    F_["hsin"] = zs(np.sin(2 * np.pi * hr / 24)); F_["hcos"] = zs(np.cos(2 * np.pi * hr / 24))
    F_["tavg"] = zs(F_["taste_r25"] + F_["taste_b14"] + F_["taste_sph"])
names = list(FV)
L = lambda p: np.load(p).astype(float).ravel(); pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
def load_rows(path, rows):
    v = L(path); r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(VA_ROWS).values
    out = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); return np.where(np.isnan(out), np.nanmedian(out), out)
zst = lambda v: zs(pr(v))
offs = [L(f"{W}/fm_f24_va.npy"), L(f"{W}/box3_r102_va.npy"), zst(load_rows(f"{W}/box5_r95clogit_va.npy", f"{W}/box5_r95clogit_Rva.npy")), L(f"{W}/wolf_w6b_va.npy")]
OW = np.column_stack([q - em(q) for q in offs]); OE = np.column_stack([np.ones(len(yv) // 10)] + [q.reshape(-1, 10).mean(1) for q in offs])
G_ = "box/work/gAclean"; KB = "box/work/k24bench"
BV = (L(f"{W}/box2_PROBE_P5_va.npy") + 0.0375 * zs(L(f"{G_}/box1c_gA5comp_dm_va.npy")) + 0.0175 * zs(L(f"{KB}/box2_gE_tb14max_va.npy"))
      + 0.0125 * L(f"{G_}/box1c_gA_i_limp_x_i_ctr_W_va.npy") + 0.0175 * L(f"{G_}/box1c_anti10_add_va.npy") - 0.0125 * zs(L(f"{KB}/jules_cdm_va.npy")))
BD = pr(L(f"{W}/box5_d6_base_va.npy")); GG = np.r_[-0.04:0.0401:0.0025]
for f in ("box1c_gA5comp_dm_d6", "box1c_anti10_add_d6", "box1c_gA_i_limp_x_i_ctr_W_d6"):
    x = zs(L(f"{G_}/{f}.npy")); g = max(GG, key=lambda g: A(yd, BD + g * x)); BD = BD + g * x
def halves(n):
    rng = np.random.default_rng(0); E = n // 10; return [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
HV, HD = halves(len(yv)), halves(len(yd))
def col(F, a, b, arm, resid):
    p = F[a] * F[b]
    if arm == "W":
        c = p - em(p)
        if resid: c = c - OW @ np.linalg.lstsq(OW, c, rcond=None)[0]
        return zs(c)
    pe_ = p.reshape(-1, 10).mean(1)
    if resid: pe_ = pe_ - OE @ np.linalg.lstsq(OE, pe_, rcond=None)[0]
    return zs(np.repeat(pe_, 10))
G = np.round(np.arange(-0.03, 0.0301, 0.0025), 4)
def gate(y, B, c, H):
    out = []
    for rp in range(2):
        for s in (0, 1):
            tr = H[rp] if s == 0 else ~H[rp]; g = max(G, key=lambda gg: A(y[tr], B[tr] + gg * c[tr])); out.append((float(g), A(y[~tr], B[~tr] + g * c[~tr]) - A(y[~tr], B[~tr])))
    return out
def job(j):
    a, b, arm = j; cv = col(FV, a, b, arm, True); cd = col(FD, a, b, arm, False)
    return a, b, arm, gate(yv, BV, cv, HV), gate(yd, BD, cd, HD)
def wauc(y, sc, w):
    o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
if __name__ == "__main__":
    jobs = [(a, b, arm) for a in ("taste_r25", "taste_anti", "tavg", "taste_b14", "i_lclk", "i_ctr", "i_limp", "u_lev", "u_hc", "rep", "h_len") for b in ("hsin", "hcos") for arm in ("W", "E")]
    print(f"{len(names)} features {names}; {len(jobs)} columns; val base AUC {A(yv, BV):.5f}, d6 base AUC {A(yd, BD):.5f}", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 80) as p: res = p.map(job, jobs, chunksize=1)
    rows = []
    for a, b, arm, v, d in res:
        gv = np.median([q[0] for q in v]); dv = [q[1] for q in v]; dd = [q[1] for q in d]; gd = np.median([q[0] for q in d])
        rows.append(dict(x=a, y=b, arm=arm, val_sel=np.mean(dv[:2]), val_con=np.mean(dv[2:]), val_pos=sum(q > 0 for q in dv), sel2=all(q > 0 for q in dv[:2]), con2=all(q > 0 for q in dv[2:]),
                         gval=gv, d6=np.mean(dd), d6_pos=sum(q > 0 for q in dd), gd6=gd, gv_all=";".join(f"{q[0]:g}" for q in v), gd_all=";".join(f"{q[0]:g}" for q in d)))
    tab = pd.DataFrame(rows).sort_values("val_con", ascending=False); tab.to_csv(f"{OUT}/r162_table.tsv", sep="\t", index=False)
    pre = tab[tab.sel2 & tab.con2 & (tab.d6 > 0) & (tab.d6_pos >= 3) & (np.sign(tab.gval) == np.sign(tab.gd6)) & (tab.gval != 0)]
    print(tab.head(15).to_string(index=False), flush=True)
    print(f"\npre-boot pass (val sel2 & con2 & d6 rule): {len(pre)}", flush=True)
    E = len(yv) // 10; g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
    for _, r in pre.iterrows():
        cv = col(FV, r.x, r.y, r.arm, True); gs = [float(q) for q in r.gv_all.split(";")][2:]
        st = BV.copy(); st[~HV[1]] = (BV + gs[0] * cv)[~HV[1]]; st[HV[1]] = (BV + gs[1] * cv)[HV[1]]
        ds = np.array([wauc(yv, st, w) - wauc(yv, BV, w) for w in Wb]); P = (ds > 0).mean()
        print(f"{'PASS' if P >= 0.85 else 'fail'} {r.x} x {r.y} [{r.arm}]: val sel {r.val_sel:+.6f} con {r.val_con:+.6f} P {P:.3f} (g {r.gval:+.4f}) | d6 {r.d6:+.6f} ({r.d6_pos}/4, g {r.gd6:+.4f})", flush=True)
        if P >= 0.85:
            np.save(f"{OUT}/r162_{r.x}_x_{r.y}_{r.arm}_va.npy", cv.astype(np.float32)); np.save(f"{OUT}/r162_{r.x}_x_{r.y}_{r.arm}_d6.npy", col(FD, r.x, r.y, r.arm, False).astype(np.float32))
