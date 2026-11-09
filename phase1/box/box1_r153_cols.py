#!/usr/bin/env python3
"""box1 R153 ev build: GRID A stack built with TASTE weighting TW (env: anti-decay tau days, weights exp(min((cut-t)/tau,30)); TW=0 -> baseline).
Then ADD column = zs(composite_TW - proj on composite_base), projection coef fitted on val. Based on box1_gridA_cols.py:
VAL + EVAL sides of the GRID A stack columns (P5 stack: taste_r25 x i_lclk [W], taste_r25 x u_lev [W], i_lastclk^2 [E],
taste_r25 x u_hc [E], taste_b14 x h_len [W]) with EXACTLY box1_gridA.py's construction. Features on each side are computed strictly
before that side's cutoff (val: C4 on the pool val rows; eval: C7 on all eval.npz rows, histories < C7 incl. eval histories), z-scored
within the side; product -> W: demeaned within event, E: event mean; residualised on P5's offsets (f24 / R102 / std probit-rank r95 /
W6b; within parts for W, event means + 1 for E) with the regression coefficients FITTED ON VAL and applied to both sides; final z-score
within the side (= the val column used in GRID A). Val side is asserted equal to box/work/gridA/win_*_va.npy.
Writes box/work/gridA/up/box1_gA_<name>_{va,ev}.npy (va pool va_rowidx order, ev eval.npz r_rowid order).
"""
import os, numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
NI = 50000; T0, DAY = 1737331200, 86400; C4, C7 = T0 + 4 * DAY, T0 + 7 * DAY; W = "box/work/combo13"; OUT = "box/work/gridA/up153"; TAU = float(os.environ.get("TAU", 10)); os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); Ev = np.load("data/eval.npz")
r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64); rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); zs = lambda x: (x - x.mean()) / (x.std() + 1e-12)
NU = int(max(eu.max(), Ev["e_user"].max(), T["r_user"].max())) + 1
o = np.argsort(r_ev, kind="stable"); hc_ev = r_c[o].reshape(-1, 10).max(1)
def side(cut):
    pre = rt < cut
    if cut == C4:
        Z = np.load("adx/pool_rg/pool_r6_rg.npz"); rows = Z["va_rowidx"]; u, i, ev = r_u[rows], r_i[rows], r_ev[rows]; te = ets[ev]; hlen = np.diff(T["h_off"])[ev]
        hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hi = T["h_item"].astype(np.int64); ht = T["h_ts"]
        V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64)); jb = np.load("box/work/wolfin/up/wolfin_joint_b14_c4.npz")
    else:
        u, i, ev = Ev["r_user"].astype(np.int64), Ev["r_item"].astype(np.int64), Ev["r_ev"].astype(np.int64); te = Ev["e_ts"][ev]; hlen = np.diff(Ev["h_off"])[ev]
        hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(Ev["e_user"], np.diff(Ev["h_off"]))].astype(np.int64)
        hi = np.r_[T["h_item"], Ev["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], Ev["h_ts"]]
        V = unit(np.load("box/work/r25/sphfit_c1737936000_k24_r25gb1.npy").astype(np.float64)); jb = np.load("box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz")
    hk = ht < cut; cl = pre & (r_c == 1)
    cu = np.r_[hu[hk], r_u[cl]]; ci = np.r_[hi[hk], r_i[cl]]; ct = np.r_[ht[hk], rt[cl]]
    Us = np.zeros((NU, 8)); np.add.at(Us, cu, V[ci]); U = unit(Us)
    f = {}
    f["taste_r25"] = (U[u] * V[i]).sum(1)
    w = np.exp(np.minimum((cut - ct) / (TAU * 86400.0), 30)); Ua = np.zeros((NU, 8)); np.add.at(Ua, cu, V[ci] * w[:, None]); f["taste_anti"] = (unit(Ua)[u] * V[i]).sum(1)
    Ub, Vb = jb["U"].astype(np.float64), unit(jb["V"].astype(np.float64)); f["taste_b14"] = (Ub[u] * Vb[i]).sum(1)
    imp = np.bincount(r_i[pre], minlength=NI).astype(float); clk = np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=NI)
    f["i_lclk"] = np.log1p(clk)[i]
    lastic = np.full(NI, -1, np.int64); np.maximum.at(lastic, r_i[cl], rt[cl]); f["i_lastclk"] = np.where(lastic[i] > 0, np.log1p((te - lastic[i]) / 3600), np.log1p(1000))
    pe = ets < cut; nev = np.bincount(eu[pe], minlength=NU).astype(float); f["u_lev"] = np.log1p(nev)[u]
    hcn = np.bincount(eu[pe], weights=hc_ev[pe].astype(float), minlength=NU); f["u_hc"] = ((hcn + 0.63 * 9) / (nev + 9))[u]
    f["h_len"] = np.log1p(hlen.astype(float))
    return {k: zs(v) for k, v in f.items()}, ev
zst = lambda v: zs(ndtri(rankdata(v) / (len(v) + 1)))
def offs(sd):
    if sd == "va":
        Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]
        r = np.load(f"{W}/box5_r95clogit_Rva.npy"); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
        v = np.load(f"{W}/box5_r95clogit_va.npy").ravel().astype(float); r95 = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); r95 = np.where(np.isnan(r95), np.nanmedian(r95), r95)
        return [np.load(f"{W}/fm_f24_va.npy").ravel().astype(float), np.load(f"{W}/box3_r102_va.npy").ravel().astype(float), zst(r95), np.load(f"{W}/wolf_w6b_va.npy").ravel().astype(float)]
    rv = np.load(f"{W}/box5_r95clogit_Rev.npy"); r95 = np.empty(len(rv)); r95[rv] = np.load(f"{W}/box5_r95clogit_ev.npy").ravel().astype(float)
    return [np.load(f"{W}/fm_f24_ev.npy").ravel().astype(float), np.load(f"{W}/box3_r102_ev.npy").ravel().astype(float), zst(r95), np.load(f"{W}/wolf_w6b_ev.npy").ravel().astype(float)]
STACK = [("taste_r25", "i_lclk", "W"), ("taste_r25", "u_lev", "W"), ("i_lastclk", "i_lastclk", "E"), ("taste_r25", "u_hc", "E"), ("taste_b14", "h_len", "W"), ("taste_anti", "i_lclk", "W"), ("taste_anti", "u_lev", "W"), ("taste_anti", "u_hc", "E")]
GG = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}
CV, CE = {}, {}
Fv, evv = side(C4); Fe, eve = side(C7); Ov, Oe = offs("va"), offs("ev")
def gmean(v, ev):
    _, inv = np.unique(ev, return_inverse=True); c = np.bincount(inv); return (np.bincount(inv, weights=v) / c)[inv], inv
for a, b, arm in STACK:
    pv, pe_ = Fv[a] * Fv[b], Fe[a] * Fe[b]
    if arm == "W":
        mv, _ = gmean(pv, evv); me, _ = gmean(pe_, eve); cv, ce = pv - mv, pe_ - me
        Xv = np.column_stack([o - gmean(o, evv)[0] for o in Ov]); Xe = np.column_stack([o - gmean(o, eve)[0] for o in Oe])
        beta = np.linalg.lstsq(Xv, cv, rcond=None)[0]; cv, ce = cv - Xv @ beta, ce - Xe @ beta
    else:
        mv, _ = gmean(pv, evv); me, _ = gmean(pe_, eve)
        Xv = np.column_stack([np.ones(len(pv))] + [gmean(o, evv)[0] for o in Ov]); Xe = np.column_stack([np.ones(len(pe_))] + [gmean(o, eve)[0] for o in Oe])
        # fit on events (one row per event) as in GRID A; applying to the row-repeated event means is the same fit
        beta = np.linalg.lstsq(Xv[::10], mv[::10], rcond=None)[0]; cv, ce = mv - Xv @ beta, me - Xe @ beta
    cv, ce = zs(cv), zs(ce); nm = f"{a}_x_{b}_{arm}"
    CV[nm], CE[nm] = cv, ce
    try:
        ref = np.load(f"box/work/gridA/win_{nm}_va.npy").astype(float); print(f"{nm}: val corr with GRID A column {np.corrcoef(cv, ref)[0, 1]:.6f}", flush=True)
    except FileNotFoundError: print(nm, "new", flush=True)
def compo(D, anti):
    return sum(g * D[k.replace("taste_r25", "taste_anti") if anti else k] for k, g in GG.items())
bv, be, av, ae = zs(compo(CV, 0)), zs(compo(CE, 0)), zs(compo(CV, 1)), zs(compo(CE, 1))
k = np.dot(av, bv) / np.dot(bv, bv); rv, re_ = zs(av - k * bv), zs(ae - k * be)
print(f"TAU {TAU}: corr(anti, base) val {np.corrcoef(av, bv)[0, 1]:.4f} ev {np.corrcoef(ae, be)[0, 1]:.4f}; proj k {k:.4f}; ADD sd-ratio check ev finite {np.isfinite(re_).all()}", flush=True)
ref = np.load(f"box/work/gridA/r153b_anti_{TAU:g}_add_va.npy").astype(float) if os.path.exists(f"box/work/gridA/r153b_anti_{TAU:g}_add_va.npy") else None
if ref is not None: print(f"val ADD corr with R153b column {np.corrcoef(rv, ref)[0, 1]:.6f}", flush=True)
np.save(f"{OUT}/box1_r153anti{TAU:g}_add_va.npy", rv.astype(np.float32)); np.save(f"{OUT}/box1_r153anti{TAU:g}_add_ev.npy", re_.astype(np.float32))
