#!/usr/bin/env python3
"""d6 MIRROR of box3_walk_hess_val.py (same 13 names, same u units, same grid / pair order / fit / array layout) -> box/work/walk/hess_d6.npz.
Base  = RAY's pre-rank d6 score: 0.6·probit_rank(P5d) + 0.4·probit_rank(P9d), P5d / P9d exactly as box3_ray_read.py (P5d fresh AUC 0.844194).
Units: u = θ·s_k with s_k = box3's VAL s_u_per_native (read from hess_val.npz), so θ means the same native dose on both surfaces.
Native d6 columns: z + winsor 0.1/99.9 on the d6 rows' own constants (no val constants for d6 pieces) for gA5 / tb14max / limpctrW / anti10 /
cdm / jb015 (magpie_d6_jb015bu03 = the C6 build of magpie_f24jb015bu03); RAW for L1 / J6-n16; SCALE = the d6 offset term itself (0.07·f24,
0.034·W6b, 0.02·R102, r95off). s2pt: NO d6 build exists -> its row / column is NaN. AUC on the 31,165 fresh d6 events (not in the C4 pool)
and on 4 house test halves of them (rng(0) over fresh events, 2 reps × 2 halves, test = ~h as box3).  NP=78 python box/box1_hess_d6.py"""
import hashlib, itertools, json, multiprocessing as mp, os
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ld(p, m): assert md5(p) == m, f"md5 {p} {md5(p)} != {m}"; return np.load(p).astype(np.float64).ravel()
I = "box/work/walk/d6in/"
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
T = np.load("data/train.npz"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
rows = ld(I + "box5_d6_rows.npy", "dec258b6").astype(np.int64); N6 = len(rows); y6 = T["r_click"][rows].astype(int)
F = json.load(open("box/work/r170/r170_final_weights.json")); C = json.load(open(I + "box3_r171_X_d6_columns.json"))
X = np.load(I + "box3_r171_X_d6.npy"); assert md5(I + "box3_r171_X_d6.npy") == "0feebc2e" and C["columns"] == F["names"]
w = np.array(F["w_p5_control_all_c4"]); keep = ~np.isnan(X).any(0); X, w = X[:, keep], w[keep]
off = {"f24": 0.07 * ld(I + "magpie_d6_f24.npy", "6f3a4afd"), "R102": 0.02 * ld(I + "magpie_d6_r102.npy", "90894ee8"),
       "W6b": 0.034 * ld(I + "wolf_w6b_d6.npy", "a9416101"), "r95": ld(I + "box5_r95off_d6.npy", "f7b82c80")}
P5d = norm.ppf(rankdata((X * w).sum(1) / w.sum()) / (N6 + 1)) + sum(off.values())
R9 = json.load(open("box/work/autob/P9_L1_staged/recipe.json"))["g"]
z = lambda v: (v - v.mean()) / v.std()
def zw(v):
    q = z(v); lo, hi = np.percentile(q, [0.1, 99.9]); return np.clip(q, lo, hi)
PC = {"gA5": ("box1c_gA5comp_dm_d6", "61c8b8d5"), "tb14max": ("box2_tb14max_d6", "af738ec3"), "gF_limpctrW": ("box1c_gA_i_limp_x_i_ctr_W_d6", "3fa257c0"),
      "anti10": ("box1c_anti10_add_d6", "4d387b35"), "cdm": ("jules_cdm_meansim_d6", "3cabc473"), "L1": ("box4_L1_d6", "44f60f09")}
raw = {k: ld(I + f + ".npy", m) for k, (f, m) in PC.items()}
P9d = P5d + sum(R9[k] * (raw[k] if k == "L1" else z(raw[k])) for k in PC)          # box3_ray_read.py's P9 rebuild, unchanged
BASE = 0.6 * pr(P5d) + 0.4 * pr(P9d)
HV = np.load("box/work/walk/hess_val.npz"); assert md5("box/work/walk/hess_val.npz") == "9e371bc1"
names = [str(n) for n in HV["names"]]; S = HV["s_u_per_native"].astype(float); UG = HV["u_grid"].astype(float); K = len(names)
DIR = {"gA5": zw(raw["gA5"]), "tb14max": zw(raw["tb14max"]), "limpctrW": zw(raw["gF_limpctrW"]), "anti10": zw(raw["anti10"]), "cdm": zw(raw["cdm"]),
       "L1": raw["L1"], "s2pt": None, "J6": ld(I + "box1_j6n16_d6.npy", "6340fa7f"), "jb015": zw(ld("box/work/bu08/magpie_d6_jb015bu03.npy", "399410c7")),
       "f24_scale": off["f24"], "W6b_scale": off["W6b"], "R102_scale": off["R102"], "r95_scale": off["r95"]}
assert list(DIR) == names, (list(DIR), names)
ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T["r_ev"][vri])); assert int(fresh.sum()) == 31165
fe = np.flatnonzero(fresh); rng = np.random.default_rng(0); TI = [fe]
for rep in range(2):
    h = rng.random(len(fe)) < 0.5; TI += [fe[~h], fe[h]]                                # box3 order: [~h, h] as house tests of [h, ~h]
TR = [(e[:, None] * 10 + np.arange(10)).ravel() for e in TI]
UNIT = {k: (DIR[k] / S[i] if DIR[k] is not None else None) for i, k in enumerate(names)}   # +1 u = θ = 1/s_k native
def pair_job(ij):
    i, j = ij; out = np.full((11, 11, len(TR)), np.nan)
    if UNIT[names[i]] is None or UNIT[names[j]] is None: return ij, out
    for p, ua in enumerate(UG):
        for q, ub in enumerate(UG):
            sc = BASE + ua * UNIT[names[i]] + ub * UNIT[names[j]]
            for t, ix in enumerate(TR): out[p, q, t] = AUC(y6[ix], sc[ix])
    return ij, out
if __name__ == "__main__":
    print(f"P5d fresh AUC {AUC(y6[TR[0]], P5d[TR[0]]):.6f} (box3 0.844194) | BASE fresh {AUC(y6[TR[0]], BASE[TR[0]]):.6f}", flush=True)
    pairs = list(itertools.combinations(range(K), 2))
    with mp.get_context("fork").Pool(int(os.environ.get("NP", 78))) as P: res = dict(P.map(pair_job, pairs, chunksize=1))
    uu, vv = np.meshgrid(UG, UG, indexing="ij"); Xd = np.column_stack([np.ones(121), uu.ravel(), vv.ravel(), 0.5 * uu.ravel() ** 2, 0.5 * vv.ravel() ** 2, (uu * vv).ravel()])
    NT = len(TR); G = np.zeros((NT, K)); Gn = np.zeros(K); H = np.zeros((NT, K, K)); Hn = np.zeros((K, K))
    for (i, j), g in res.items():
        if np.isnan(g).any(): H[:, i, j] = H[:, j, i] = np.nan; continue
        for t in range(NT):
            c = np.linalg.lstsq(Xd, g[:, :, t].ravel(), rcond=None)[0]
            G[t, i] += c[1]; G[t, j] += c[2]; H[t, i, i] += c[3]; H[t, j, j] += c[4]; H[t, i, j] = H[t, j, i] = c[5]
        Gn[i] += 1; Gn[j] += 1; Hn[i, i] += 1; Hn[j, j] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        G /= Gn; dI = np.arange(K); H[:, dI, dI] /= Hn[dI, dI]
    ks = names.index("s2pt"); G[:, ks] = np.nan; H[:, ks, :] = np.nan; H[:, :, ks] = np.nan
    base_auc = np.array([AUC(y6[ix], BASE[ix]) for ix in TR])
    np.savez("box/work/walk/hess_d6.npz", names=np.array(names), s_u_per_native=S, u_grid=UG, grad_u=G, hess_u=H, base_auc=base_auc,
             pairs=np.array(pairs), grids=np.stack([res[p] for p in pairs]), tests=np.array(["fresh_d6"] + [f"house_test_h{h}" for h in range(4)]))
    print(f"hess_d6.npz written, md5 {md5('box/work/walk/hess_d6.npz')}; base AUC fresh {base_auc[0]:.6f}", flush=True)
    HV_G = HV["grad_u"]; print(f"{'dir':12s} {'grad_u d6':>10s} {'grad_u val':>10s} {'H_kk d6':>9s} {'H_kk val':>9s} | d6 grad_u per house half", flush=True)
    for k, n in enumerate(names):
        print(f"{n:12s} {G[0, k]:+10.5f} {HV_G[0, k]:+10.5f} {H[0, k, k]:+9.4f} {HV['hess_u'][0, k, k]:+9.4f} | {' '.join(f'{G[t, k]:+.5f}' for t in range(1, NT))}", flush=True)
    ok = [k for k in range(K) if k != ks]; Hd, Gd = H[0][np.ix_(ok, ok)], G[0][ok]
    print("d6 Hessian eigenvalues (12 dirs):", np.round(np.linalg.eigvalsh(Hd), 4), flush=True)
    # transfer check: val in-sample optimum (box3's, 12 dirs without s2pt) evaluated on the d6 quadratic
    Hv, Gv = HV["hess_u"][0][np.ix_(ok, ok)], HV["grad_u"][0][ok]; us = -np.linalg.solve(Hv, Gv)
    print(f"val-optimum u* (12 dirs) -> val quad gain {(Gv @ us + .5 * us @ Hv @ us) * 1e6:+.1f}e-6, d6 quad gain {(Gd @ us + .5 * us @ Hd @ us) * 1e6:+.1f}e-6 "
          f"(|u*| max {abs(us).max():.3f}, grid ±0.05)", flush=True)
