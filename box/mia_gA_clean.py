#!/usr/bin/env python3
"""mia: CLEAN rebuild of box1's GRID A taste-family columns with a Rocchio-pool switch (Marsellus 03:24; leak audit 03:23).
Same formulas as box/box1_gridA.py / box1_gridA2.py / box1_gridA_cols.py / box1_r153_cols.py (line refs below); the only
change is the click pool the Rocchio users (taste_r25, taste_sph, taste_anti) are built from:
  POOL=orig : box1's pool = history entries h_ts < cut of ALL train events (and, on ev, the eval histories) + label clicks < cut,
              not deduped (gridA.py:21-22, gridA_cols.py:23,27-32, r153_cols.py:25,29-33)
  POOL=uniq : the same set, np.unique on (user, item, ts)
  POOL=cut  : [DEFAULT] history entries only from train events with e_ts < cut OR the scored events themselves (va / d6 rows'
              events; on ev the eval histories), then np.unique on (user, item, ts) = what is visible at prediction time, no
              post-cut activity, symmetric across sides
Entry points (one command each, run from the repo root on box1):
  SIDE=vaev python box/mia_gA_clean.py   -> va (C4, pool va_rowidx order) + ev (C7, eval.npz row order). Residualised on P5's
        offsets f24 / R102 / r95 (std probit-rank) / W6b with coefficients fitted on VA, applied to both (gridA_cols.py:56-67);
        anti10 projection k fitted on va (r153_cols.py:79-80).
  SIDE=d6   python box/mia_gA_clean.py   -> d6 (C6, rows D6_ROWS = box5_d6_rows.npy), box1's d6 convention (02:45 / 03:08 posts):
        unit-sd W-demeaned / E-mean products, NOT residualised (no offsets on d6 rows); anti10 k fitted on d6 itself;
        taste_b14 from the C4 joint fit by default (B14_D6 to override, e.g. box/work/r101c6/joint_b14.npz).
Columns written to OUT (default box/work/gA_clean/<POOL>/), names = box1's + '_<POOL>' tag:
  gA5:    box1_gA_taste_r25_x_i_lclk_W, box1_gA_taste_r25_x_u_lev_W, box1_gA_i_lastclk_x_i_lastclk_E, box1_gA_taste_r25_x_u_hc_E,
          box1_gA_taste_b14_x_h_len_W, and box1_gA5 (= raw GG-weighted sum, the d6 'composite' form; consumers std it)
  lean-3: box1_gA_i_age_x_h_len_W, box1_gA_i_limp_x_i_ctr_W, box1_gA2_T3_i_age_x_h_len_E (taste_avg = zs(r25 + b14 + sph))
  anti10: box1_r153anti10_add (TAU env, default 10)
md5 (8 chars) printed for every file. REFDIR=<dir with box1's registered files> prints corr / max|d| vs them (use POOL=orig
first to check the reproduction, then the default POOL=cut for the clean files).
Paths (env-overridable): DATA=data POOLNPZ=adx/pool_rg/pool_r6_rg.npz COMBO=box/work/combo13 (offsets, as gridA_cols)
  R25=box/work/r25/sphfit_c{cut}_k24_r25gb1.npy  SPH=box/work/k24/sphfit_c{cut}_k24_lw.npy
  B14_VA=box/work/wolfin/up/wolfin_joint_b14_c4.npz  B14_EV=box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz  B14_D6=(= B14_VA)
"""
import hashlib
import os

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

E_ = os.environ.get
SIDE = E_("SIDE", "vaev"); POOL = E_("POOL", "cut"); TAU = float(E_("TAU", 10)); assert POOL in ("orig", "uniq", "cut") and SIDE in ("vaev", "d6")
NI = 50000; T0, DAY = 1737331200, 86400; C4, C6, C7 = T0 + 4 * DAY, T0 + 6 * DAY, T0 + 7 * DAY
D = E_("DATA", "data"); W = E_("COMBO", "box/work/combo13"); OUT = E_("OUT", f"box/work/gA_clean/{POOL}"); os.makedirs(OUT, exist_ok=True)
T = np.load(f"{D}/train.npz"); Ev = np.load(f"{D}/eval.npz")
r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64)
rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
zs = lambda x: (x - x.mean()) / (x.std() + 1e-12)
NU = int(max(eu.max(), Ev["e_user"].max(), T["r_user"].max())) + 1
o_ = np.argsort(r_ev, kind="stable"); hc_ev = r_c[o_].reshape(-1, 10).max(1)
T_hev = np.repeat(np.arange(len(ets)), np.diff(T["h_off"]))
B14_VA = E_("B14_VA", "box/work/wolfin/up/wolfin_joint_b14_c4.npz")
B14 = {C4: B14_VA, C7: E_("B14_EV", "box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz"), C6: E_("B14_D6", B14_VA)}
GG = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015,
      "taste_b14_x_h_len_W": 0.005}                                     # r153_cols.py:56 / box3_bundle.py gA
STACK = [("taste_r25", "i_lclk", "W"), ("taste_r25", "u_lev", "W"), ("i_lastclk", "i_lastclk", "E"), ("taste_r25", "u_hc", "E"),
         ("taste_b14", "h_len", "W"), ("taste_anti", "i_lclk", "W"), ("taste_anti", "u_lev", "W"), ("taste_anti", "u_hc", "E"),
         ("i_age", "h_len", "W"), ("i_limp", "i_ctr", "W"), ("T3_i_age", "h_len", "E")]


def build_pool(cut, scored_ev, with_eval):
    """returns cu, ci, ct (user, item, ts) of the Rocchio click pool for POOL."""
    hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hi = T["h_item"].astype(np.int64); ht = T["h_ts"]
    if POOL == "cut":
        keep_ev = ets < cut
        if len(scored_ev): keep_ev[np.asarray(scored_ev, np.int64)] = True      # the scored rows' own visible histories
        hsel = (ht < cut) & keep_ev[T_hev]
    else:
        hsel = ht < cut
    hu, hi, ht = hu[hsel], hi[hsel], ht[hsel]
    if with_eval:                                                        # ev side: the eval histories (all < C7: first event per user)
        xu = np.repeat(Ev["e_user"], np.diff(Ev["h_off"])).astype(np.int64); xm = Ev["h_ts"] < cut
        hu, hi, ht = np.r_[hu, xu[xm]], np.r_[hi, Ev["h_item"].astype(np.int64)[xm]], np.r_[ht, Ev["h_ts"][xm]]
    cl = (rt < cut) & (r_c == 1)
    cu, ci, ct = np.r_[hu, r_u[cl]], np.r_[hi, r_i[cl]], np.r_[ht, rt[cl]].astype(np.int64)
    n0 = len(cu)
    if POOL != "orig":
        k = np.unique(np.stack([cu, ci, ct], 1), axis=0); cu, ci, ct = k[:, 0], k[:, 1], k[:, 2]
    print(f"  pool[{POOL}] cut {cut}: {n0:,} entries -> {len(cu):,}", flush=True)
    return cu, ci, ct


def side(cut, rows=None):
    """features (z-scored within side) + event ids for the side; rows = train row indices (va / d6) or None (= eval.npz)."""
    if rows is not None:
        u, i, ev = r_u[rows], r_i[rows], r_ev[rows]; te = ets[ev]; hlen = np.diff(T["h_off"])[ev]
        cu, ci, ct = build_pool(cut, np.unique(ev), False)
    else:
        u, i, ev = Ev["r_user"].astype(np.int64), Ev["r_item"].astype(np.int64), Ev["r_ev"].astype(np.int64); te = Ev["e_ts"][ev]
        hlen = np.diff(Ev["h_off"])[ev]; cu, ci, ct = build_pool(cut, [], True)
    assert (te >= cut).all()
    pre = rt < cut; cl = pre & (r_c == 1)

    def rocchio(V, w=None):
        Us = np.zeros((NU, V.shape[1])); np.add.at(Us, cu, V[ci] if w is None else V[ci] * w[:, None]); return unit(Us)
    f = {}
    V25 = unit(np.load(E_("R25", "box/work/r25/sphfit_c{cut}_k24_r25gb1.npy").format(cut=cut)).astype(np.float64))
    f["taste_r25"] = (rocchio(V25)[u] * V25[i]).sum(1)                                           # gridA_cols.py:32-34
    wa = np.exp(np.minimum((cut - ct) / (TAU * 86400.0), 30)); f["taste_anti"] = (rocchio(V25, wa)[u] * V25[i]).sum(1)   # r153_cols.py:37
    jb = np.load(B14[cut]); Ub, Vb = jb["U"].astype(np.float64), unit(jb["V"].astype(np.float64)); f["taste_b14"] = (Ub[u] * Vb[i]).sum(1)
    Vs = unit(np.load(E_("SPH", "box/work/k24/sphfit_c{cut}_k24_lw.npy").format(cut=cut)).astype(np.float64))
    f["taste_sph"] = (rocchio(Vs)[u] * Vs[i]).sum(1)                                             # gridA.py:30
    imp = np.bincount(r_i[pre], minlength=NI).astype(float); clk = np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=NI)
    f["i_lclk"] = np.log1p(clk)[i]; f["i_limp"] = np.log1p(imp)[i]; f["i_ctr"] = ((clk + 0.063 * 50) / (imp + 50))[i]   # gridA.py:31-32
    first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(first, r_i[pre], rt[pre])
    f["i_age"] = np.where(first[i] < te, np.log1p((te - first[i]) / 3600), 0.0)                  # gridA.py:33
    lastic = np.full(NI, -1, np.int64); np.maximum.at(lastic, r_i[cl], rt[cl])
    f["i_lastclk"] = np.where(lastic[i] > 0, np.log1p((te - lastic[i]) / 3600), np.log1p(1000))  # gridA.py:34
    pe = ets < cut; nev = np.bincount(eu[pe], minlength=NU).astype(float); f["u_lev"] = np.log1p(nev)[u]
    hcn = np.bincount(eu[pe], weights=hc_ev[pe].astype(float), minlength=NU); f["u_hc"] = ((hcn + 0.63 * 9) / (nev + 9))[u]
    f["h_len"] = np.log1p(hlen.astype(float))
    F = {k: zs(v) for k, v in f.items()}
    F["taste_avg"] = zs(F["taste_r25"] + F["taste_b14"] + F["taste_sph"])                        # gridA2.py:32
    return F, ev


def gmean(v, ev):
    _, inv = np.unique(ev, return_inverse=True); c = np.bincount(inv); return (np.bincount(inv, weights=v) / c)[inv]


def prod(F, a, b):
    return F["taste_avg"] * F[a[3:]] * F[b] if a.startswith("T3_") else F[a] * F[b]


def name(a, b, arm):
    return (f"box1_gA2_{a}_x_{b}_{arm}" if a.startswith("T3_") else f"box1_gA_{a}_x_{b}_{arm}")


zst = lambda v: zs(ndtri(rankdata(v) / (len(v) + 1)))


def offs(sd):                                                            # gridA_cols.py:44-51
    if sd == "va":
        vri = np.load(E_("POOLNPZ", "adx/pool_rg/pool_r6_rg.npz"))["va_rowidx"]
        r = np.load(f"{W}/box5_r95clogit_Rva.npy"); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
        v = np.load(f"{W}/box5_r95clogit_va.npy").ravel().astype(float); r95 = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)])
        r95 = np.where(np.isnan(r95), np.nanmedian(r95), r95)
        return [np.load(f"{W}/fm_f24_va.npy").ravel().astype(float), np.load(f"{W}/box3_r102_va.npy").ravel().astype(float), zst(r95), np.load(f"{W}/wolf_w6b_va.npy").ravel().astype(float)]
    rv = np.load(f"{W}/box5_r95clogit_Rev.npy"); r95 = np.empty(len(rv)); r95[rv] = np.load(f"{W}/box5_r95clogit_ev.npy").ravel().astype(float)
    return [np.load(f"{W}/fm_f24_ev.npy").ravel().astype(float), np.load(f"{W}/box3_r102_ev.npy").ravel().astype(float), zst(r95), np.load(f"{W}/wolf_w6b_ev.npy").ravel().astype(float)]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()[:8]


def save(nm, side_tag, v):
    p = f"{OUT}/{nm}_{POOL}_{side_tag}.npy"; np.save(p, v.astype(np.float32)); line = f"{os.path.basename(p)}  md5 {md5(p)}  rows {len(v):,}"
    rd = E_("REFDIR")
    if rd and os.path.exists(f"{rd}/{nm}_{side_tag}.npy"):
        r = np.load(f"{rd}/{nm}_{side_tag}.npy").astype(np.float64).ravel()
        line += f"  | vs registered {nm}_{side_tag}: corr {np.corrcoef(v, r)[0, 1]:.6f} max|d| {np.abs(v - r).max():.2e}"
    print(line, flush=True)


if E_("REPORT"):
    # REPORT mode (Marsellus 03:28): one decision table from already-built files; no rebuild.
    #   REPORT=1 FINAL=<FINAL va score> [ORIGDIR=box/work/gA_clean/orig] [CUTDIR=box/work/gA_clean/cut] python box/mia_gA_clean.py
    # For each FINAL component k (weight w_k, env W_<k>): base_k = FINAL − w_k * orig_k (component removed), then per val day
    # (0/1/2 after C4, osprey box6_perday_lean3.py protocol: house halves rng(0), g per train half on GRID, delta on the test
    # half restricted to that day, mean over the 4 halves) the out-of-fold marginal of: orig at fixed w_k, orig refit, cut refit.
    # Plus corr(orig, cut) on va / ev / d6 and KS(ev vs va) of the cut column (va-standardised, and shape-only).
    from scipy.stats import ks_2samp
    from sklearn.metrics import roc_auc_score as AUC
    OD, CD_ = E_("ORIGDIR", "box/work/gA_clean/orig"), E_("CUTDIR", "box/work/gA_clean/cut")

    def ld(d, nm, tag, sd):
        for p in (f"{d}/{nm}_{tag}_{sd}.npy", f"{d}/{nm}_{sd}.npy"):
            if os.path.exists(p):
                return np.load(p).astype(np.float64).ravel()
        return None
    COMPW = {"box1_gA5": float(E_("W_GA5", 0.0375)), "box1_gA_i_age_x_h_len_W": float(E_("W_IAGEW", -0.0175)),
             "box1_gA_i_limp_x_i_ctr_W": float(E_("W_ILIMP", 0.0125)), "box1_gA2_T3_i_age_x_h_len_E": float(E_("W_T3", -0.0125)),
             f"box1_r153anti{TAU:g}_add": float(E_("W_ANTI", 0.0175))}
    SUB = [name(a, b, arm) for a, b, arm in STACK[:5]]
    Z_ = np.load(E_("POOLNPZ", "adx/pool_rg/pool_r6_rg.npz")); y = Z_["y_va"].astype(int); vri = Z_["va_rowidx"]
    FIN = np.load(E_("FINAL")).astype(np.float64).ravel(); assert len(FIN) == len(y)
    day = np.clip((ets[r_ev[vri]] - C4) // DAY, 0, 2); En = len(y) // 10
    rg = np.random.default_rng(0); HV = []
    for _ in range(2):
        h = np.repeat(rg.random(En) < 0.5, 10); HV += [h, ~h]
    GR = np.round(np.arange(-0.05, 0.0501, 0.0025), 4)

    def perday(base, x, gfix=None):
        out = np.zeros((4, 3)); al = np.zeros(4); gs = []
        for h in range(4):
            tr, te = HV[h], ~HV[h]
            g = gfix if gfix is not None else max(GR, key=lambda v: AUC(y[tr], base[tr] + v * x[tr])); gs.append(g)
            al[h] = AUC(y[te], base[te] + g * x[te]) - AUC(y[te], base[te])        # all test events (event-weighted)
            for d in range(3):
                ix = te & (day == d); out[h, d] = AUC(y[ix], base[ix] + g * x[ix]) - AUC(y[ix], base[ix])
        return out.mean(0), al.mean(), gs
    fmt = lambda m: " ".join(f"{v * 1e5:+6.1f}" for v in m)
    print(f"val events per day 0/1/2: {[int((day[::10] == d).sum()) for d in range(3)]}")
    print(f"\n{'column':36s} {'corr(orig,cut) va / ev / d6':30s} {'KS ev-va cut (shape)':22s}")
    for nm in list(COMPW) + SUB:
        cs = []
        for sd in ("va", "ev", "d6"):
            o, c = ld(OD, nm, "orig", sd), ld(CD_, nm, "cut", sd)
            cs.append(f"{np.corrcoef(o, c)[0, 1]:.4f}" if o is not None and c is not None and len(o) == len(c) else "  -   ")
        cv, ce = ld(CD_, nm, "cut", "va"), ld(CD_, nm, "cut", "ev"); ks = "-"
        if cv is not None and ce is not None:
            mu, sdv = cv.mean(), cv.std() + 1e-12
            ks = f"{ks_2samp((cv - mu) / sdv, (ce - mu) / sdv).statistic:.4f} ({ks_2samp(zs(cv), zs(ce)).statistic:.4f})"
        print(f"{nm:36s} {' / '.join(cs):30s} {ks}")
    print(f"\nper-day out-of-fold marginal on FINAL − w_k·orig_k (e-5, day0 day1 day2 | all test events, 4-half mean); gA5 enters as zs(composite)")
    for nm, w in COMPW.items():
        o, c = ld(OD, nm, "orig", "va"), ld(CD_, nm, "cut", "va")
        if o is None or c is None:
            print(f"  {nm}: missing va file(s)"); continue
        if nm == "box1_gA5":
            o, c = zs(o), zs(c)
        base = FIN - w * o
        for lab, x, gf in (("orig fixed w", o, w), ("orig refit", o, None), ("CUT refit", c, None)):
            m, tot, gs = perday(base, x, gf)
            print(f"  {nm:34s} {lab:12s} [{fmt(m)}] | {tot * 1e5:+6.1f}  g {[round(float(v), 4) for v in gs]}")
    print("REPORT_DONE")
    raise SystemExit

if SIDE == "vaev":
    vri = np.load(E_("POOLNPZ", "adx/pool_rg/pool_r6_rg.npz"))["va_rowidx"]
    print("va side (C4)", flush=True); Fv, evv = side(C4, vri)
    print("ev side (C7)", flush=True); Fe, eve = side(C7, None)
    Ov, Oe = offs("va"), offs("ev"); CV, CE = {}, {}
    for a, b, arm in STACK:
        pv, pe_ = prod(Fv, a, b), prod(Fe, a, b); mv, me = gmean(pv, evv), gmean(pe_, eve)
        if arm == "W":
            Xv = np.column_stack([o - gmean(o, evv) for o in Ov]); Xe = np.column_stack([o - gmean(o, eve) for o in Oe])
            cv, ce = pv - mv, pe_ - me; beta = np.linalg.lstsq(Xv, cv, rcond=None)[0]; cv, ce = cv - Xv @ beta, ce - Xe @ beta
        else:
            Xv = np.column_stack([np.ones(len(pv))] + [gmean(o, evv) for o in Ov]); Xe = np.column_stack([np.ones(len(pe_))] + [gmean(o, eve) for o in Oe])
            _, first_row = np.unique(evv, return_index=True)
            beta = np.linalg.lstsq(Xv[first_row], mv[first_row], rcond=None)[0]; cv, ce = mv - Xv @ beta, me - Xe @ beta
        CV[(a, b, arm)], CE[(a, b, arm)] = zs(cv), zs(ce)
    sides = [("va", CV), ("ev", CE)]
else:
    rows = np.load(E_("D6_ROWS", "box5_d6_rows.npy")).astype(np.int64)
    assert len(rows) % 10 == 0 and (r_ev[rows].reshape(-1, 10) == r_ev[rows][::10][:, None]).all()
    print("d6 side (C6)", flush=True); Fd, evd = side(C6, rows); CD = {}
    for a, b, arm in STACK:
        p = prod(Fd, a, b); m = gmean(p, evd); CD[(a, b, arm)] = zs(p - m) if arm == "W" else zs(m)
    sides = [("d6", CD)]

for tag, C in sides:
    for a, b, arm in STACK:
        if a != "taste_anti":
            save(name(a, b, arm), tag, C[(a, b, arm)])
    comp = lambda anti: sum(g * C[(k.split("_x_")[0].replace("taste_r25", "taste_anti") if anti else k.split("_x_")[0],
                                   k.split("_x_")[1].rsplit("_", 1)[0], k.rsplit("_", 1)[1])] for k, g in GG.items())
    C["_g5raw"], C["_a5"] = comp(False), comp(True)
    save("box1_gA5", tag, C["_g5raw"])
# anti10 ADD = zs(anti composite − k * gA5 composite), both z-scored first; k from va (vaev) or from d6 itself (d6)
fit = sides[0][1]; bv, av = zs(fit["_g5raw"]), zs(fit["_a5"]); kk = float(np.dot(av, bv) / np.dot(bv, bv))
print(f"anti TAU {TAU:g}: corr(anti, gA5) on {sides[0][0]} {np.corrcoef(av, bv)[0, 1]:.4f}, projection k {kk:.4f}", flush=True)
for tag, C in sides:
    save(f"box1_r153anti{TAU:g}_add", tag, zs(zs(C["_a5"]) - kk * zs(C["_g5raw"])))
print(f"done: POOL={POOL} SIDE={SIDE} -> {OUT}")
