#!/usr/bin/env python3
"""box4 R171 second read (independent code; box3 13:52 / 14:05 inputs): R170 final weights (r170_final_weights.json a5571aa9) vs P5's control
counts, scored on d6. X_d6 = box3_r171_X_d6.npy 0feebc2e (351,380 x 29, box5_d6_rows dec258b6 order, rank-normalised within d6, NaN = 11 held;
held members dropped in BOTH arms, weights renormalised over the 18 present). Post = probit(rank(blend)) + d6 offsets at P5's g: 0.07 f24
(6f3a4afd) + 0.02 R102 (90894ee8) + 0.034 W6b (a9416101) + r95 in P5's form (0.147 eventmean(z) + 0.059 (z - eventmean(z)), z = std probit-rank
of box5_r95clogit_c6_va 6cf4c9a6; built here, checked vs box3's f7b82c80 by value). Fresh d6 = events NOT in the C4 pool (decides); full d6 record.
Event bootstrap 1000 of the AUC delta (arm W - control)."""
import hashlib, json
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
D = "../box4_r98/d6"; md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
for f, m in (("box3_r171_X_d6.npy", "0feebc2e"), ("box5_d6_rows.npy", "dec258b6"), ("box5_d6_y.npy", "1d9fc130"), ("magpie_d6_f24.npy", "6f3a4afd"),
             ("magpie_d6_r102.npy", "90894ee8"), ("wolf_w6b_d6.npy", "a9416101"), ("box5_r95clogit_c6_va.npy", "6cf4c9a6")):
    assert md5(f"{D}/{f}") == m, (f, md5(f"{D}/{f}"))
assert md5("box/work/r170/r170_final_weights.json") == "a5571aa9"
W = json.load(open("box/work/r170/r170_final_weights.json")); C = json.load(open(f"{D}/box3_r171_X_d6_columns.json"))
names = W["names"]; cn = C["names"] if isinstance(C, dict) and "names" in C else C["columns"] if isinstance(C, dict) and "columns" in C else C
assert list(cn) == names, "column order != weights names"
X = np.load(f"{D}/box3_r171_X_d6.npy").astype(np.float64); y = np.load(f"{D}/box5_d6_y.npy").astype(int).ravel(); rows = np.load(f"{D}/box5_d6_rows.npy")
L = lambda f: np.load(f"{D}/{f}").astype(np.float64).ravel()
x = L("box5_r95clogit_c6_va.npy"); z = norm.ppf(rankdata(x) / (len(x) + 1)); z = (z - z.mean()) / z.std(); m = np.repeat(z.reshape(-1, 10).mean(1), 10)
r95 = 0.147 * m + 0.059 * (z - m)
OFF = 0.07 * L("magpie_d6_f24.npy") + 0.02 * L("magpie_d6_r102.npy") + 0.034 * L("wolf_w6b_d6.npy") + r95
present = ~np.isnan(X).any(0); held = [n for n, p in zip(names, present) if not p]; assert sorted(held) == sorted(W["held"]), (held, W["held"])
Xp = X[:, present]
def score(w):
    w = np.asarray(w, float)[present]; b = Xp @ w / w.sum(); return norm.ppf(rankdata(b) / (len(b) + 1)) + OFF
w0, w1 = np.asarray(W["w_p5_control_all_c4"], float), np.asarray(W["w_r170_W"], float)
print(f"present {present.sum()} / 29; dropped weight share control {w0[~present].sum() / w0.sum():.3f}, arm {w1[~present].sum() / w1.sum():.3f}", flush=True)
s0, s1 = score(w0), score(w1)
T = np.load("data/train.npz"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
fresh = ~np.isin(T["r_ev"][rows], np.unique(T["r_ev"][vri])); nf = fresh.reshape(-1, 10)[:, 0].sum()
assert (fresh.reshape(-1, 10) == fresh.reshape(-1, 10)[:, :1]).all()
print(f"fresh d6 events {nf:,} of {len(y) // 10:,}", flush=True)
def read(mask, lab, B=1000):
    d = AUC(y[mask], s1[mask]) - AUC(y[mask], s0[mask]); ev = np.flatnonzero(mask).reshape(-1, 10); r = np.random.default_rng(0); bt = []
    for _ in range(B):
        ix = ev[r.integers(0, len(ev), len(ev))].ravel(); bt.append(AUC(y[ix], s1[ix]) - AUC(y[ix], s0[ix]))
    bt = np.array(bt); print(f"{lab}: delta {d:+.7f}  boot P {(bt > 0).mean():.3f}  p10 {np.percentile(bt, 10):+.7f}  (AUC control {AUC(y[mask], s0[mask]):.5f})", flush=True)
read(fresh, "FRESH d6 (decides)"); read(np.ones(len(y), bool), "FULL d6 (record)")
