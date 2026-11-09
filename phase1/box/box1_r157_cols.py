#!/usr/bin/env python3
"""box1 R157 cols: CLEAN builder + taste_cnt (Rocchio weight = # legit windows showing the click: histories of events < cut + each user's FIRST scored event) and its gA5-form ADD residualised on [gA5 comp, anti10 ADD] (va-fitted). Based on: box1 CLEAN rebuild (mia leak audit 03:19 / Marsellus 03:23-03:27) of every box1 component in the final set, on va (C4), ev (C7), d6 (C6)
with ONE pool definition, identical on all sides:
  Rocchio click pool = unique (user, item, ts) over [history entries (h_ts < cut) of events with e_ts < cut OR of the side's scored events]
                       + slate clicks of train events < cut.
(old pool: history entries of ALL train (+eval) events, no dedupe -> each pre-cut click weighted by #later windows showing it.)
Columns (GRID A construction: z-scored features within side, product, W = within-event demeaned / E = event mean; va/ev residualised on
P5's offsets f24 / R102 / r95 (std probit-rank) / W6b with coefficients FITTED ON VA and applied to ev; d6 NOT residualised (no offsets);
final z-score within side):
  gA5 parts: taste_r25 x i_lclk W, taste_r25 x u_lev W, i_lastclk^2 E, taste_r25 x u_hc E, taste_b14 x h_len W  + composite at internal g's
  anti10 ADD: gA5 composite with taste_anti (Rocchio weights exp(min((cut - ts)/10 d, 30))) residualised on the gA5 composite (k fit on va)
  lean-3: i_age x h_len W, i_limp x i_ctr W, T3 = taste_avg x i_age x h_len E (taste_avg = zs(zs r25 + zs b14 + zs sph-lw))
Writes box/work/gAclean/box1c_<name>_{va,ev,d6}.npy (va pool va_rowidx order, ev eval.npz row order, d6 box5_d6_rows order) and prints
corr new vs old where old files exist.   POOL=old reproduces the old construction (sanity).
  python box/box1_gA_clean.py
"""
import os, numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
NI = 50000; T0, DAY = 1737331200, 86400; C4, C6, C7 = T0 + 4 * DAY, T0 + 6 * DAY, T0 + 7 * DAY
W = "box/work/combo13"; OUT = "box/work/r157"; os.makedirs(OUT, exist_ok=True); POOL = os.environ.get("POOL", "clean")
T = np.load("data/train.npz"); Ev = np.load("data/eval.npz")
r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64); rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); zs = lambda x: (x - x.mean()) / (x.std() + 1e-12)
NU = int(max(eu.max(), Ev["e_user"].max(), T["r_user"].max())) + 1
o = np.argsort(r_ev, kind="stable"); hc_ev = r_c[o].reshape(-1, 10).max(1)
hlenT = np.diff(T["h_off"]); hlenE = np.diff(Ev["h_off"])
hevT = np.repeat(np.arange(len(hlenT)), hlenT); hevE = np.repeat(np.arange(len(hlenE)), hlenE)
VA_ROWS = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; D6_ROWS = np.load(f"{W}/box5_d6_rows.npy").astype(np.int64)
VEC = {C4: ("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy", "box/work/k24/sphfit_c1737676800_k24_lw.npy", "box/work/wolfin/up/wolfin_joint_b14_c4.npz"),
       C6: ("box/work/r25/sphfit_c1737849600_k24_r25gb1.npy", "box/work/k24/sphfit_c1737849600_k24_lw.npy", "box/work/wolfin/up/wolfin_joint_b14_c4.npz"),
       C7: ("box/work/r25/sphfit_c1737936000_k24_r25gb1.npy", "box/work/k24/sphfit_c1737936000_k24_lw.npy", "box/work/wolfin/up/wolfin_joint_ev_b14_c7.npz")}
def side(sd):
    cut = {"va": C4, "d6": C6, "ev": C7}[sd]; pre = rt < cut; cl = pre & (r_c == 1)
    if sd == "ev":
        u, i, ev = Ev["r_user"].astype(np.int64), Ev["r_item"].astype(np.int64), Ev["r_ev"].astype(np.int64); te = Ev["e_ts"][ev]; hlen = hlenE[ev]
        keepT = np.ones(len(hevT), bool); keepE = np.ones(len(hevE), bool)        # all train events < C7; all eval events are scored
        hu = np.r_[eu[hevT][keepT], Ev["e_user"].astype(np.int64)[hevE][keepE]]; hi = np.r_[T["h_item"][keepT], Ev["h_item"][keepE]].astype(np.int64); ht = np.r_[T["h_ts"][keepT], Ev["h_ts"][keepE]]
    else:
        rows = VA_ROWS if sd == "va" else D6_ROWS; u, i, ev = r_u[rows], r_i[rows], r_ev[rows]; te = ets[ev]; hlen = hlenT[ev]
        if POOL == "old": keepT = np.ones(len(hevT), bool)
        else:
            sc = np.zeros(len(ets), bool); sc[ev] = True; keepT = (ets[hevT] < cut) | sc[hevT]
        hu = eu[hevT][keepT]; hi = T["h_item"][keepT].astype(np.int64); ht = T["h_ts"][keepT]
    hk = ht < cut
    # legit window counts: windows of events < cut + each user's FIRST scored event
    if sd == "ev":
        e_u = Ev["e_user"].astype(np.int64); e_t = Ev["e_ts"]; oo = np.lexsort((e_t, e_u)); firstE = np.zeros(len(e_u), bool); firstE[oo[np.r_[True, e_u[oo][1:] != e_u[oo][:-1]]]] = True
        wmask = np.r_[np.ones(len(hevT), bool), firstE[hevE]]
    else:
        wmask = np.ones(len(hu), bool)        # va / d6: scored events are already one (first) event per user
    kfun = lambda a, b, c: (a * NI + b) * 4000000 + (c.astype(np.int64) - 1737000000)
    kw = np.unique(kfun(hu[hk & wmask], hi[hk & wmask], ht[hk & wmask]), return_counts=True)
    cu = np.r_[hu[hk], r_u[cl]]; ci = np.r_[hi[hk], r_i[cl]]; ct = np.r_[ht[hk], rt[cl]].astype(np.int64)
    n0 = len(cu)
    if POOL != "old":
        key = np.unique(np.stack([cu, ci, ct], 1), axis=0); cu, ci, ct = key[:, 0], key[:, 1], key[:, 2]
    print(f"[{sd}] pool {POOL}: {n0:,} entries -> {len(cu):,} after dedupe ({len(cu) / n0:.3f}); slate clicks {int(cl.sum()):,}", flush=True)
    kp_ = kfun(cu, ci, ct); pos = np.searchsorted(kw[0], kp_); okk = (pos < len(kw[0])) & (kw[0][np.minimum(pos, len(kw[0]) - 1)] == kp_)
    cnt = np.ones(len(cu)); cnt[okk] = kw[1][pos[okk]]; print(f"[{sd}] mean legit-window count {cnt.mean():.2f}", flush=True)
    p25, psph, pjb = VEC[cut]
    V = unit(np.load(p25).astype(np.float64)); Vs = unit(np.load(psph).astype(np.float64)); jb = np.load(pjb)
    def roc(Vm, w=None):
        S = np.zeros((NU, Vm.shape[1])); np.add.at(S, cu, Vm[ci] * (1.0 if w is None else w[:, None])); return unit(S)
    f = {"taste_r25": (roc(V)[u] * V[i]).sum(1), "taste_sph": (roc(Vs)[u] * Vs[i]).sum(1),
         "taste_anti": (roc(V, np.exp(np.minimum((cut - ct) / (10 * 86400.0), 30)))[u] * V[i]).sum(1), "taste_cnt": (roc(V, cnt)[u] * V[i]).sum(1)}
    Ub, Vb = jb["U"].astype(np.float64), unit(jb["V"].astype(np.float64)); f["taste_b14"] = (Ub[u] * Vb[i]).sum(1)
    imp = np.bincount(r_i[pre], minlength=NI).astype(float); clk = np.bincount(r_i[pre], weights=r_c[pre].astype(float), minlength=NI)
    f["i_lclk"] = np.log1p(clk)[i]; f["i_limp"] = np.log1p(imp)[i]; f["i_ctr"] = ((clk + 0.063 * 50) / (imp + 50))[i]
    first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(first, r_i[pre], rt[pre]); f["i_age"] = np.where(first[i] < te, np.log1p((te - first[i]) / 3600), 0.0)
    lastic = np.full(NI, -1, np.int64); np.maximum.at(lastic, r_i[cl], rt[cl]); f["i_lastclk"] = np.where(lastic[i] > 0, np.log1p((te - lastic[i]) / 3600), np.log1p(1000))
    pe = ets < cut; nev = np.bincount(eu[pe], minlength=NU).astype(float); f["u_lev"] = np.log1p(nev)[u]
    hcn = np.bincount(eu[pe], weights=hc_ev[pe].astype(float), minlength=NU); f["u_hc"] = ((hcn + 0.63 * 9) / (nev + 9))[u]
    f["h_len"] = np.log1p(hlen.astype(float))
    F = {k: zs(v) for k, v in f.items()}; F["taste_avg"] = zs(F["taste_r25"] + F["taste_b14"] + F["taste_sph"])
    return F, ev
zst = lambda v: zs(ndtri(rankdata(v) / (len(v) + 1)))
def offs(sd):
    if sd == "va":
        r = np.load(f"{W}/box5_r95clogit_Rva.npy"); pos = pd.Series(np.arange(len(r)), index=r).reindex(VA_ROWS).values
        v = np.load(f"{W}/box5_r95clogit_va.npy").ravel().astype(float); r95 = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); r95 = np.where(np.isnan(r95), np.nanmedian(r95), r95)
        return [np.load(f"{W}/fm_f24_va.npy").ravel().astype(float), np.load(f"{W}/box3_r102_va.npy").ravel().astype(float), zst(r95), np.load(f"{W}/wolf_w6b_va.npy").ravel().astype(float)]
    rv = np.load(f"{W}/box5_r95clogit_Rev.npy"); r95 = np.empty(len(rv)); r95[rv] = np.load(f"{W}/box5_r95clogit_ev.npy").ravel().astype(float)
    return [np.load(f"{W}/fm_f24_ev.npy").ravel().astype(float), np.load(f"{W}/box3_r102_ev.npy").ravel().astype(float), zst(r95), np.load(f"{W}/wolf_w6b_ev.npy").ravel().astype(float)]
def gmean(v, ev):
    _, inv = np.unique(ev, return_inverse=True); return (np.bincount(inv, weights=v) / np.bincount(inv))[inv]
S = {sd: side(sd) for sd in ("va", "ev", "d6")}; O = {"va": offs("va"), "ev": offs("ev")}
def prod(F, a, b): return F["taste_avg"] * F[a[3:]] * F[b] if a.startswith("T3_") else F[a] * F[b]
COLS = [("taste_r25", "i_lclk", "W"), ("taste_r25", "u_lev", "W"), ("i_lastclk", "i_lastclk", "E"), ("taste_r25", "u_hc", "E"), ("taste_b14", "h_len", "W"),
        ("taste_anti", "i_lclk", "W"), ("taste_anti", "u_lev", "W"), ("taste_anti", "u_hc", "E"),
        ("taste_cnt", "i_lclk", "W"), ("taste_cnt", "u_lev", "W"), ("taste_cnt", "u_hc", "E"),
        ("i_age", "h_len", "W"), ("i_limp", "i_ctr", "W"), ("T3_i_age", "h_len", "E")]
C = {}
for a, b, arm in COLS:
    nm = f"{a}_x_{b}_{arm}"; P = {sd: prod(S[sd][0], a, b) for sd in S}; out = {}
    if arm == "W":
        cen = {sd: P[sd] - gmean(P[sd], S[sd][1]) for sd in S}
        X = {sd: np.column_stack([q - gmean(q, S[sd][1]) for q in O[sd]]) for sd in O}
        beta = np.linalg.lstsq(X["va"], cen["va"], rcond=None)[0]; out = {sd: zs(cen[sd] - X[sd] @ beta) for sd in O}; out["d6"] = zs(cen["d6"])
    else:
        m = {sd: gmean(P[sd], S[sd][1]) for sd in S}
        X = {sd: np.column_stack([np.ones(len(m[sd]))] + [gmean(q, S[sd][1]) for q in O[sd]]) for sd in O}
        beta = np.linalg.lstsq(X["va"][::10], m["va"][::10], rcond=None)[0]; out = {sd: zs(m[sd] - X[sd] @ beta) for sd in O}; out["d6"] = zs(m["d6"])
    C[nm] = out
GG = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}
comp = {sd: sum(g * C[k][sd] for k, g in GG.items()) for sd in S}
anti = {sd: zs(sum(g * C[k.replace("taste_r25", "taste_anti")][sd] for k, g in GG.items())) for sd in S}
k = np.dot(anti["va"], zs(comp["va"])) / np.dot(zs(comp["va"]), zs(comp["va"]))
add = {sd: zs(anti[sd] - k * zs(comp[sd])) for sd in S}
cntc = {sd: zs(sum(g * C[k.replace("taste_r25", "taste_cnt")][sd] for k, g in GG.items())) for sd in S}
Xr = {sd: np.column_stack([zs(comp[sd]), add[sd]]) for sd in S}; bet = np.linalg.lstsq(Xr["va"], cntc["va"], rcond=None)[0]
cadd = {sd: zs(cntc[sd] - Xr[sd] @ bet) for sd in S}
ref = "box/work/gAclean/r157_cnt_add_va.npy"
if os.path.exists(ref): print(f"va cnt ADD corr with R157 column {np.corrcoef(cadd['va'], np.load(ref).astype(float))[0, 1]:.5f}")
cmp_ = lambda a, b: np.corrcoef(a, b)[0, 1]
print(f"clean comp corr with box1c files: va {cmp_(comp['va'], np.load('box/work/gAclean/box1c_gA5comp_va.npy'))}, ev {cmp_(comp['ev'], np.load('box/work/gAclean/box1c_gA5comp_ev.npy'))}")
for sd in S: np.save(f"{OUT}/box1c_cnt_add_{sd}.npy", cadd[sd].astype(np.float32))
print("beta", bet)
raise SystemExit
OLD = {"va": {"gA5parts": "box/work/gridA/up/box1_gA_{}_va.npy", "anti10": "box/work/gridA/up153/box1_r153anti10_add_va.npy", "T3": "box/work/gridA2/win_T3_i_age_x_h_len_E_va.npy"},
       "ev": {"gA5parts": "box/work/gridA/up/box1_gA_{}_ev.npy", "anti10": "box/work/gridA/up153/box1_r153anti10_add_ev.npy"},
       "d6": {"gA5parts": "box/work/gridA/up/box1_gA_{}_d6.npy", "anti10": "box/work/gridA/up/box1_r153anti10_add_d6.npy", "T3": "box/work/gridA/up/box1_gA2_T3_i_age_x_h_len_E_d6.npy",
              "iage": "box/work/gridA/up/box1_gA_i_age_x_h_len_W_d6.npy", "ilimp": "box/work/gridA/up/box1_gA_i_limp_x_i_ctr_W_d6.npy"}}
def cmp(tag, new, path):
    if os.path.exists(path):
        old = np.load(path).astype(float).ravel(); print(f"  {tag}: corr new vs old {np.corrcoef(new, old)[0, 1]:.5f}", flush=True)
sfx = "" if POOL == "clean" else "_" + POOL
for sd in S:
    print(f"[{sd}]", flush=True)
    for nm in GG:
        np.save(f"{OUT}/box1c_gA_{nm}_{sd}{sfx}.npy", C[nm][sd].astype(np.float32)); cmp(nm, C[nm][sd], OLD[sd]["gA5parts"].format(nm))
    np.save(f"{OUT}/box1c_gA5comp_{sd}{sfx}.npy", comp[sd].astype(np.float32))
    np.save(f"{OUT}/box1c_anti10_add_{sd}{sfx}.npy", add[sd].astype(np.float32)); cmp("anti10 ADD", add[sd], OLD[sd]["anti10"])
    np.save(f"{OUT}/box1c_gA_i_age_x_h_len_W_{sd}{sfx}.npy", C["i_age_x_h_len_W"][sd].astype(np.float32)); cmp("i_age x h_len W", C["i_age_x_h_len_W"][sd], OLD[sd].get("iage", "-"))
    np.save(f"{OUT}/box1c_gA_i_limp_x_i_ctr_W_{sd}{sfx}.npy", C["i_limp_x_i_ctr_W"][sd].astype(np.float32)); cmp("i_limp x i_ctr W", C["i_limp_x_i_ctr_W"][sd], OLD[sd].get("ilimp", "-"))
    np.save(f"{OUT}/box1c_gA2_T3_i_age_x_h_len_E_{sd}{sfx}.npy", C["T3_i_age_x_h_len_E"][sd].astype(np.float32)); cmp("T3 i_age x h_len E", C["T3_i_age_x_h_len_E"][sd], OLD[sd].get("T3", "-"))
print(f"anti projection k (va) {k:.4f}", flush=True)
