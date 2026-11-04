#!/usr/bin/env python3
"""box1 R157 click-weighting variants (legit window count / slate vs hist / pop-down / anti30) — based on R156 (lee 03:31 long/short-term interest): gA5-form ADDs from SHORT-TERM user tastes on the CLEAN pool (box1_gA_clean.py's pool, va).
Variants: rk{2,3,5,10} = Rocchio over the user's k most recent unique clicks < C4; last = the last click's item vector; anti10 (control).
Each -> gA5 composite with taste_r25 replaced (same GRID A construction / P5-offset residualisation / internal g's), ADD = zs(variant
composite residualised on [clean gA5 comp, clean anti10 ADD]). Base = B176 - 0.0275 std(old gA5) + 0.0275 std(clean gA5) + 0.0175 clean anti10.
House halves rng(0), g per train half, confirm-half boot.   python box/box1_r156_recentk.py
"""
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
NI = 50000; C4 = 1737676800; W = "box/work/combo13"
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64); rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); zs = lambda x: (x - x.mean()) / (x.std() + 1e-12)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; y = Z["y_va"].astype(int); E = len(y) // 10
NU = int(max(eu.max(), r_u.max())) + 1; u, i, ev = r_u[vri], r_i[vri], r_ev[vri]; te = ets[ev]
hl = np.diff(T["h_off"]); hev = np.repeat(np.arange(len(hl)), hl); sc = np.zeros(len(ets), bool); sc[ev] = True
kp = ((ets[hev] < C4) | sc[hev]) & (T["h_ts"] < C4); pre = rt < C4; cl = pre & (r_c == 1)
key = np.unique(np.stack([np.r_[eu[hev][kp], r_u[cl]], np.r_[T["h_item"][kp].astype(np.int64), r_i[cl]], np.r_[T["h_ts"][kp], rt[cl]].astype(np.int64)], 1), axis=0)
o = np.lexsort((key[:, 2], key[:, 0])); cu, ci, ct = key[o, 0], key[o, 1], key[o, 2]          # sorted by user, then ts
rank_from_end = np.zeros(len(cu), np.int64); st = np.searchsorted(cu, np.arange(NU)); en = np.searchsorted(cu, np.arange(NU), side="right")
rank_from_end = en[cu] - 1 - np.arange(len(cu))
V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64))
def roc(w):
    S = np.zeros((NU, 8)); np.add.at(S, cu, V[ci] * w[:, None]); return unit(S)
hk_u = np.r_[eu[hev][kp]]; hk_i = T["h_item"][kp].astype(np.int64); hk_t = T["h_ts"][kp].astype(np.int64)
def kk(uu, ii, tt): return (uu * NI + ii) * 4000000 + (tt - 1737000000) // 1        # unique scalar key (ts span < 4e6 s)
kh = kk(hk_u, hk_i, hk_t); ks = kk(r_u[cl], r_i[cl], rt[cl].astype(np.int64)); kp_ = kk(cu, ci, ct)
uh, nh = np.unique(kh, return_counts=True); cnt = np.zeros(len(kp_)); pos = np.searchsorted(uh, kp_); ok = (pos < len(uh)) & (uh[np.minimum(pos, len(uh) - 1)] == kp_); cnt[ok] = nh[pos[ok]]
is_sl = np.isin(kp_, ks); cnt = np.maximum(cnt, 1.0)
print(f"pool {len(cu):,}: mean legit-window count {cnt.mean():.2f}, slate share {is_sl.mean():.3f}, hist-only share {(~is_sl).mean():.3f}", flush=True)
clk_i = np.bincount(r_i[cl], minlength=NI).astype(float)
TV = {"r25": (roc(np.ones(len(cu)))[u] * V[i]).sum(1)}
TV["cnt"] = (roc(cnt)[u] * V[i]).sum(1); TV["sqrtcnt"] = (roc(np.sqrt(cnt))[u] * V[i]).sum(1)
TV["slate3"] = (roc(1 + 2.0 * is_sl)[u] * V[i]).sum(1); TV["hist3"] = (roc(1 + 2.0 * ~is_sl)[u] * V[i]).sum(1)
TV["popdn"] = (roc(1 / np.sqrt(1 + clk_i[ci]))[u] * V[i]).sum(1)
TV["anti30"] = (roc(np.exp(np.minimum((C4 - ct) / (30 * 86400.0), 30)))[u] * V[i]).sum(1)
F = {}
clk = np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=NI); F["i_lclk"] = np.log1p(clk)[i]
lastic = np.full(NI, -1, np.int64); np.maximum.at(lastic, r_i[cl], rt[cl]); F["i_lastclk"] = np.where(lastic[i] > 0, np.log1p((te - lastic[i]) / 3600), np.log1p(1000))
pe = ets < C4; nev = np.bincount(eu[pe], minlength=NU).astype(float); F["u_lev"] = np.log1p(nev)[u]
oo = np.argsort(r_ev, kind="stable"); hc_ev = r_c[oo].reshape(-1, 10).max(1); hcn = np.bincount(eu[pe], weights=hc_ev[pe].astype(float), minlength=NU); F["u_hc"] = ((hcn + 0.63 * 9) / (nev + 9))[u]
F["h_len"] = np.log1p(hl[ev].astype(float))
jb = np.load("box/work/wolfin/up/wolfin_joint_b14_c4.npz"); F["taste_b14"] = (jb["U"].astype(np.float64)[u] * unit(jb["V"].astype(np.float64))[i]).sum(1)
F = {k: zs(v) for k, v in F.items()}
def load(path, rows=None):
    v = np.load(path).ravel().astype(float)
    if rows is None: return v
    r = np.load(rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    out = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); return np.where(np.isnan(out), np.nanmedian(out), out)
zst = lambda v: zs(ndtri(rankdata(v) / (len(v) + 1))); em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
offs = [load(f"{W}/fm_f24_va.npy"), load(f"{W}/box3_r102_va.npy"), zst(load(f"{W}/box5_r95clogit_va.npy", f"{W}/box5_r95clogit_Rva.npy")), load(f"{W}/wolf_w6b_va.npy")]
OW = np.column_stack([q - em(q) for q in offs]); OE = np.column_stack([np.ones(E)] + [q.reshape(-1, 10).mean(1) for q in offs])
def col(p, arm):
    if arm == "W": c = p - em(p); return zs(c - OW @ np.linalg.lstsq(OW, c, rcond=None)[0])
    pe_ = p.reshape(-1, 10).mean(1); return zs(np.repeat(pe_ - OE @ np.linalg.lstsq(OE, pe_, rcond=None)[0], 10))
fixed = -0.015 * col(F["i_lastclk"] ** 2, "E") + 0.005 * col(F["taste_b14"] * F["h_len"], "W")
def comp(t): tz = zs(TV[t]); return zs(fixed + 0.025 * col(tz * F["i_lclk"], "W") + 0.0175 * col(tz * F["u_lev"], "W") - 0.015 * col(tz * F["u_hc"], "E"))
D = "box/work/gAclean"; L = lambda p: np.load(p).astype(float).ravel()
gnew = zs(L(f"{D}/box1c_gA5comp_va.npy")); anew = L(f"{D}/box1c_anti10_add_va.npy")
print(f"repro: corr(comp r25, clean gA5) {np.corrcoef(comp('r25'), gnew)[0, 1]:.5f}", flush=True)
GG = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}
gold = zs(sum(g * L(f"box/work/gridA/up/box1_gA_{k}_va.npy") for k, g in GG.items()))
B = L("box/work/combo13/box3_B176_va.npy") - 0.0275 * gold + 0.0275 * gnew + 0.0175 * anew
Xr = np.column_stack([gnew, anew])
rng = np.random.default_rng(0); H = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
G = np.round(np.arange(-0.04, 0.0401, 0.0025), 4)
def ev_(t):
    c = comp(t); r = zs(c - Xr @ np.linalg.lstsq(Xr, c, rcond=None)[0]); out = []
    for rp in range(2):
        for s in (0, 1):
            tr = H[rp] if s == 0 else ~H[rp]; g = max(G, key=lambda gg: A(y[tr], B[tr] + gg * r[tr])); out.append((g, A(y[~tr], B[~tr] + g * r[~tr]) - A(y[~tr], B[~tr])))
    stt = B.copy(); stt[~H[1]] = (B + out[2][0] * r)[~H[1]]; stt[H[1]] = (B + out[3][0] * r)[H[1]]
    ds = np.array([wauc(stt, w) - wauc(B, w) for w in Wb]); np.save(f"box/work/gAclean/r157_{t}_add_va.npy", r.astype(np.float32))
    return f"{t:7s} corr(raw taste, r25) {np.corrcoef(TV[t], TV['r25'])[0, 1]:.3f} | ADD g {[float(q[0]) for q in out]} d {np.round([q[1] * 1e5 for q in out], 1)}e-5 sel {np.mean([q[1] for q in out[:2]]):+.6f} con {np.mean([q[1] for q in out[2:]]):+.6f} P {(ds > 0).mean():.3f} p10 {np.percentile(ds, 10):+.6f}"
if __name__ == "__main__":
    with Pool(len(TV)) as p:
        for line in p.imap(ev_, [t for t in TV if t != "r25"]): print(line, flush=True)
