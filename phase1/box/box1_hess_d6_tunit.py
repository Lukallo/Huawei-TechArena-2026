#!/usr/bin/env python3
"""box1 stacked-walk surface on the P5-like d6 base (Marsellus 16:49): AUC(t) on S = probit_rank(RAY_d6) + sum_k t_k d_k, fresh d6 events.
RAY_d6 = rank-uniform(0.6 probit_rank(P5d) + 0.4 probit_rank(P9d)), P5d / P9d exactly as box/box3_ray_read.py builds them (md5-asserted).
Direction units (t = 1 = one full shipped dose of that column, added on top of RAY):
  P9 pieces  gA5 tb14max gF_limpctrW anti10 cdm : g_P9 * z(piece_d6)    L1 : 0.4 * raw(L1_d6)     (P9 recipe g's, RAWK as box3)
  J6 (P10)   : 0.025 * raw(box1_j6n16_d6)                                (P10 recipe)
  jb015 (P8) : 0.07 * (jb015bu03_d6 - f24_d6)   (swap f24 -> jb015 at the f24 dose)
  f24 / R102 / W6b / r95 : that offset's current term in P5d (t = 1 doubles it, t = -1 removes it)
  s2pt (P6)  : NO d6 build exists (only box4_s2pt_va / _ev on the releases) -> omitted, NaN in the outputs.
Grid: t in linspace(-1, 1, 11) per direction (1-D) and per pair (11 x 11, others at 0). Subsets: 0 = all fresh events, 1..4 = house halves
(rng(0) 2 reps, event level, on the fresh d6 events) -> curvature error bars. Quadratic LSQ fit per pair -> g (gradient at 0), H (Hessian).
Out: box/work/walk/hess_d6_tunit.npz (names, tgrid, grid1 [S,K,11], grid2 [S,K,K,11,11], g [S,K], H [S,K,K], base_auc [S])."""
import hashlib, json, os, itertools
import numpy as np
from multiprocessing import Pool
from scipy.stats import norm, rankdata
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ldp(p, m): assert md5(p) == m, f"md5 {p}"; return np.load(p).astype(np.float64).ravel()
I = "box/work/walk/d6in/"
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
T = np.load("data/train.npz"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
rows = ldp(I + "box5_d6_rows.npy", "dec258b6").astype(np.int64); N6 = len(rows); y6 = T["r_click"][rows].astype(int)
F = json.load(open("box/work/r170/r170_final_weights.json")); C = json.load(open(I + "box3_r171_X_d6_columns.json"))
X = np.load(I + "box3_r171_X_d6.npy"); assert md5(I + "box3_r171_X_d6.npy") == "0feebc2e" and C["columns"] == F["names"]
w = np.array(F["w_p5_control_all_c4"]); keep = ~np.isnan(X).any(0); X, w = X[:, keep], w[keep]
off = {"f24": 0.07 * ldp(I + "magpie_d6_f24.npy", "6f3a4afd"), "R102": 0.02 * ldp(I + "magpie_d6_r102.npy", "90894ee8"),
       "W6b": 0.034 * ldp(I + "wolf_w6b_d6.npy", "a9416101"), "r95": ldp(I + "box5_r95off_d6.npy", "f7b82c80")}
P5d = norm.ppf(rankdata((X * w).sum(1) / w.sum()) / (N6 + 1)) + sum(off.values())
R9 = json.load(open("box/work/autob/P9_L1_staged/recipe.json"))["g"]
z = lambda v: (v - v.mean()) / v.std()
PIECES = {"gA5": ("box1c_gA5comp_dm_d6", "61c8b8d5"), "tb14max": ("box2_tb14max_d6", "af738ec3"), "gF_limpctrW": ("box1c_gA_i_limp_x_i_ctr_W_d6", "3fa257c0"),
          "anti10": ("box1c_anti10_add_d6", "4d387b35"), "cdm": ("jules_cdm_meansim_d6", "3cabc473"), "L1": ("box4_L1_d6", "44f60f09")}
dirs = {k: R9[k] * (ldp(I + f + ".npy", m) if k == "L1" else z(ldp(I + f + ".npy", m))) for k, (f, m) in PIECES.items()}
P9d = P5d + sum(dirs.values())
RAY = rankdata(0.6 * pr(P5d) + 0.4 * pr(P9d), method="ordinal") / N6
S0 = pr(RAY)
dirs["J6"] = 0.025 * ldp(I + "box1_j6n16_d6.npy", "6340fa7f")
dirs["jb015"] = 0.07 * (ldp("box/work/bu08/magpie_d6_jb015bu03.npy", "399410c7") - ldp(I + "magpie_d6_f24.npy", "6f3a4afd"))
for k in ("f24", "R102", "W6b", "r95"): dirs[k] = off[k]
names = list(dirs) + ["s2pt"]; K = len(names); KD = len(dirs)
ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T["r_ev"][vri])); assert int(fresh.sum()) == 31165
r = np.random.default_rng(0); h = [r.random(int(fresh.sum())) < 0.5 for _ in range(2)]
fe = np.flatnonzero(fresh); subs = [fe, fe[h[0]], fe[~h[0]], fe[h[1]], fe[~h[1]]]
SUBI = [(e[:, None] * 10 + np.arange(10)).ravel() for e in subs]; NS = len(SUBI)
D = np.column_stack([dirs[k] for k in names[:KD]])
TG = np.linspace(-1, 1, 11)
def auc(y, s):
    o = np.argsort(s, kind="mergesort"); s, y = s[o], y[o]; _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rk = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]; npos = y.sum(); return (rk[y == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(y) - npos))
def job(a):
    i, j = a; out = np.full((NS, 11, 11), np.nan)
    for si, ix in enumerate(SUBI):
        b, yy, di = S0[ix], y6[ix], D[ix]
        for p, ta in enumerate(TG):
            for q, tb in enumerate(TG):
                if i == j and q != 5: continue
                out[si, p, q] = auc(yy, b + ta * di[:, i] + (tb * di[:, j] if i != j else 0))
    return a, out
if __name__ == "__main__":
    print(f"d6 fresh: P5d AUC {auc(y6[SUBI[0]], P5d[SUBI[0]]):.6f} (box3 0.844194) | RAY {auc(y6[SUBI[0]], S0[SUBI[0]]):.6f} | dirs sd " +
          " ".join(f"{k} {dirs[k][SUBI[0]].std():.4f}" for k in names[:KD]), flush=True)
    pairs = [(i, j) for i in range(KD) for j in range(i, KD)]
    G1 = np.full((NS, K, 11), np.nan); G2 = np.full((NS, K, K, 11, 11), np.nan)
    with Pool(int(os.environ.get("NW", 72))) as P:
        for (i, j), o in P.imap_unordered(job, pairs):
            if i == j: G1[:, i] = o[:, :, 5]
            else: G2[:, i, j] = o; G2[:, j, i] = o.transpose(0, 2, 1)
    base = G1[:, 0, 5].copy()
    # quadratic fit per pair: f = c + gi a + gj b + .5 Hii a^2 + .5 Hjj b^2 + Hij a b  (LSQ on the 121 points)
    A_, B_ = np.meshgrid(TG, TG, indexing="ij"); A_, B_ = A_.ravel(), B_.ravel()
    M = np.column_stack([np.ones(121), A_, B_, .5 * A_ ** 2, .5 * B_ ** 2, A_ * B_])
    g = np.full((NS, K), np.nan); H = np.full((NS, K, K), np.nan); rms = np.full((NS, K, K), np.nan)
    M1 = np.column_stack([np.ones(11), TG, .5 * TG ** 2])
    for s in range(NS):
        for i in range(KD):
            c1 = np.linalg.lstsq(M1, G1[s, i], rcond=None)[0]; g[s, i] = c1[1]; H[s, i, i] = c1[2]
        for i in range(KD):
            for j in range(i + 1, KD):
                c2, *_ = np.linalg.lstsq(M, G2[s, i, j].ravel(), rcond=None); H[s, i, j] = H[s, j, i] = c2[5]
                rms[s, i, j] = rms[s, j, i] = np.sqrt(np.mean((M @ c2 - G2[s, i, j].ravel()) ** 2))
    os.makedirs("box/work/walk", exist_ok=True)
    np.savez("box/work/walk/hess_d6_tunit.npz", names=np.array(names), tgrid=TG, grid1=G1, grid2=G2, g=g, H=H, fit_rms=rms, base_auc=base,
             subsets=np.array(["all_fresh", "h0", "~h0", "h1", "~h1"]), units=np.array([__doc__]))
    print("1-D (all fresh): gradient g and curvature H_kk (e-6 per unit t), single-direction optimum t* = -g/H, gain:")
    for i, k in enumerate(names[:KD]):
        ts = -g[0, i] / H[0, i, i] if H[0, i, i] < 0 else np.nan
        print(f"  {k:12s} g {g[0, i] * 1e6:+8.1f} [halves {' '.join(f'{v * 1e6:+.0f}' for v in g[1:, i])}]  H {H[0, i, i] * 1e6:+8.1f}  t* {ts:+.2f}  gain {(-.5 * g[0, i] ** 2 / H[0, i, i]) * 1e6 if H[0, i, i] < 0 else np.nan:+.1f}e-6", flush=True)
    print(f"max pair fit rms {np.nanmax(rms[0]) * 1e6:.2f}e-6; md5 {md5('box/work/walk/hess_d6_tunit.npz')}", flush=True)
