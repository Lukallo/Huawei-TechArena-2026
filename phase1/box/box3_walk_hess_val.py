#!/usr/bin/env python3
"""VAL quadratic AUC surface on top of RAY's val side (Marsellus 16:49), box3 -> box/work/walk/hess_val.npz.
Base  = RAY's pre-rank val score: 0.6·probit_rank(P5_va) + 0.4·probit_rank(P9_va) (raymond_blend.py's form; P5_va 6653aceb, P9_va 1e404085).
Directions D_k, each in its NATIVE build units (unit = adding 1.0·column to P5's native val score, as the builders do), converted to the
base's probit-rank units by / sd(P5_va native) = 1.2562 (RAY's base ≈ probit rank, sd ≈ 1):
  z-scored with val constants + winsor 0.1/99.9 (build_ratkoV95 convention): gA5, t_b14_max, i_limp×i_ctr, anti10, cdm, s2pt, jb015bu03
  RAW (build_ratkoV95.py:45): L1, J6-n16
  SCALE of a shipped P5 offset (unit = +100 % of the shipped part): f24 (0.07·fm_f24), W6b (0.034·w6b), R102 (0.02·r102), r95 (r95off)
Grid per direction: θ_k with θ_k·s_k in linspace(−0.05, 0.05, 11) probit-sd units (s_k = sd(D_k)/1.2562). For every PAIR (i, j) an 11×11
grid, AUC on full val AND on each of the 4 house test halves (gate.py rng(0), 2 reps × 2 halves); quadratic fit per pair in u = θ·s.
Outputs: grad (u units) and full Hessian H (diag averaged over the 12 pairs it appears in), the same per half, s_k (u per native unit),
the raw AUC grids, base AUCs. CAVEAT: val is IN-SAMPLE for P9's pieces (their g's were fit on val) and for P5's offset scales.
  NP=64 python box/box3_walk_hess_val.py
"""
import hashlib, itertools, json, multiprocessing as mp, os
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ld(p, m): assert md5(p) == m, f"md5 {p} {md5(p)} != {m}"; return np.load(p).astype(np.float64).ravel()
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); N = len(y); E = N // 10
P5 = ld("box/work/box3/probe_p5/box2_PROBE_P5_va.npy", "6653aceb"); P9 = ld("box/work/autob/P9_L1_staged/P9_va.npy", "1e404085")
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
BASE = 0.6 * pr(P5) + 0.4 * pr(P9); SD5 = P5.std()
def zw(v):
    z = (v - v.mean()) / v.std(); lo, hi = np.percentile(z, [0.1, 99.9]); return np.clip(z, lo, hi)
DIR = {
    "gA5": zw(ld("box/work/gAc/box1c_gA5comp_dm_va.npy", "d9b601b4")),
    "tb14max": zw(ld("box/work/gA/box2_gE_tb14max_va.npy", "80f34c48")),
    "limpctrW": zw(ld("box/work/gAc/box1c_gA_i_limp_x_i_ctr_W_va.npy", "0cf5e60f")),
    "anti10": zw(ld("box/work/gAc/box1c_anti10_add_va.npy", "4662c531")),
    "cdm": zw(ld("box/work/jules/jules_cdm_va.npy", "4527850c")),
    "L1": ld("box/work/L1/box4_L1_va.npy", "7fe9af0e"),
    "s2pt": zw(ld("box/work/box3/probe_p6/box4_s2pt_va.npy", "3fe4c597")),
    "J6": ld("box/work/jules/n16/box1_j6n16_va.npy", "d0c6a162"),
    "jb015": zw(ld("box/work/r151/magpie_f24jb015bu03_va.npy", "06906e8d")),
    "f24_scale": 0.07 * ld("box/work/box3/c13in/fm_f24_va.npy", md5("box/work/box3/c13in/fm_f24_va.npy")),
    "W6b_scale": 0.034 * ld("box/work/w6b/wolf_w6b_va.npy", "f35f2475"),
    "R102_scale": 0.02 * ld("box/work/r102/r102_va.npy", md5("box/work/r102/r102_va.npy")),
    "r95_scale": ld("box/work/box3/probe_p4/r95off_va.npy", "0c1ba2a2"),
}
names = list(DIR); K = len(names)
U = {k: DIR[k] / SD5 for k in names}                       # base (probit-rank) units per native unit
S = np.array([U[k].std() for k in names])                  # u per native unit
UG = np.linspace(-0.05, 0.05, 11)
rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
TESTS = [np.ones(N, bool)] + [~h for h in halves]          # full val, then the 4 house test halves
def pair_job(ij):
    i, j = ij; a, b = names[i], names[j]; da = U[a] / S[i]; db = U[b] / S[j]   # unit-u directions
    out = np.zeros((11, 11, len(TESTS)))
    for p, ua in enumerate(UG):
        for q, ub in enumerate(UG):
            sc = BASE + ua * da + ub * db
            for t, m in enumerate(TESTS): out[p, q, t] = AUC(y[m], sc[m])
    return ij, out
pairs = list(itertools.combinations(range(K), 2))
with mp.get_context("fork").Pool(int(os.environ.get("NP", 64))) as P: res = dict(P.map(pair_job, pairs, chunksize=1))
uu, vv = np.meshgrid(UG, UG, indexing="ij"); Xd = np.column_stack([np.ones(121), uu.ravel(), vv.ravel(), 0.5 * uu.ravel() ** 2, 0.5 * vv.ravel() ** 2, (uu * vv).ravel()])
T = len(TESTS); G = np.zeros((T, K)); Gn = np.zeros(K); H = np.zeros((T, K, K)); Hn = np.zeros((K, K))
for (i, j), g in res.items():
    for t in range(T):
        c = np.linalg.lstsq(Xd, g[:, :, t].ravel(), rcond=None)[0]
        G[t, i] += c[1]; G[t, j] += c[2]; H[t, i, i] += c[3]; H[t, j, j] += c[4]; H[t, i, j] = H[t, j, i] = c[5]
    Gn[i] += 1; Gn[j] += 1; Hn[i, i] += 1; Hn[j, j] += 1
G /= Gn; dI = np.arange(K); H[:, dI, dI] /= Hn[dI, dI]
base_auc = np.array([AUC(y[m], BASE[m]) for m in TESTS])
os.makedirs("box/work/walk", exist_ok=True)
np.savez("box/work/walk/hess_val.npz", names=np.array(names), s_u_per_native=S, u_grid=UG, grad_u=G, hess_u=H, base_auc=base_auc,
         pairs=np.array(pairs), grids=np.stack([res[p] for p in pairs]), tests=np.array(["full"] + [f"house_test_h{h}" for h in range(4)]))
print(f"hess_val.npz written, md5 {md5('box/work/walk/hess_val.npz')}; base AUC full {base_auc[0]:.6f}", flush=True)
print(f"{'dir':12s} {'s(u/native)':>11s} {'grad_u full':>12s} {'H_kk full':>12s} | grad_u per house half", flush=True)
for k, n in enumerate(names):
    print(f"{n:12s} {S[k]:11.5f} {G[0, k]:+12.6f} {H[0, k, k]:+12.6f} | {' '.join(f'{G[t, k]:+.5f}' for t in range(1, T))}", flush=True)
ev = np.linalg.eigvalsh(H[0]); print("full-val Hessian eigenvalues:", np.round(ev, 5), flush=True)
if (ev < 0).all():
    ustar = -np.linalg.solve(H[0], G[0]); gain = -0.5 * G[0] @ np.linalg.solve(H[0], G[0])
    print("unconstrained val optimum (IN-SAMPLE, record): θ native =", {n: round(float(ustar[k] / S[k]), 4) for k, n in enumerate(names)}, f"gain {gain:+.6f}", flush=True)
