#!/usr/bin/env python3
"""AA on top of the exposure team blend. Rank blend (1-w)*rank(ours) + w*rank(AA V31), w in {0.15, 0.25, 0.35},
re-ranked into (0, 1). Never writes AA's CSV verbatim (each file must have Spearman vs AA <= 0.995).

Expected gain: the Q0 binormal blend-gain model (r5l_aa_theory.py). Its two constants are back-solved from
data/aa/theory.txt (they reproduce every entry to 5e-6): diversity-bonus calibration k = 0.753 and within-class
r = 0.9564 for AA vs the old team file (eval Spearman rho_old). For the new base, r = 0.9564 + (rho_new - rho_old).

  python r5l_aa_expo.py BASE_EV.npy [TAG]   # BASE_EV in final_Rev row order -> submission_r5_expo_aa_w{15,25,35}.csv
  python r5l_aa_expo.py --check a.csv ...   # format check against submission_team_greedy_tsn.csv
"""
import sys

import numpy as np
import polars as pl
from scipy.stats import norm, rankdata, spearmanr

REF = "submission_team_greedy_tsn.csv"


def check(path):
    ref = pl.read_csv(REF); df = pl.read_csv(path)
    assert df.columns == ref.columns == ["rowid", "predicted_probability"], df.columns
    assert df.height == ref.height == 529390, df.height
    assert df["rowid"].to_list() == ref["rowid"].to_list(), "rowids / order differ from the accepted board file"
    p = df["predicted_probability"]
    assert p.null_count() == 0 and p.is_nan().sum() == 0 and p.is_between(0, 1, closed="none").all()
    return df


if sys.argv[1] == "--check":
    for f in sys.argv[2:]:
        df = check(f); print(f"{f}: OK ({df.height} rows, min {df['predicted_probability'].min():.3g}, "
                             f"max {df['predicted_probability'].max():.6g})")
    sys.exit()

E = np.load("data/eval.npz"); R = np.load("data/final_Rev.npy")
rid = E["r_rowid"][R]
assert rid.tolist() == pl.read_csv(REF)["rowid"].to_list()
base = np.load(sys.argv[1]); TAG = sys.argv[2] if len(sys.argv) > 2 else "r5_expo_aa"
assert len(base) == len(rid) and np.isfinite(base).all()
aa = np.load("data/aa/aa_ev.npy")[R]; old = np.load("data/aa/team_ev.npy")[R]
rho_old, rho_new = spearmanr(aa, old).correlation, spearmanr(aa, base).correlation
K_CAL, R_OLD = 0.753, 0.9564
r_new = R_OLD + (rho_new - rho_old)
print(f"Spearman AA vs old team {rho_old:.5f}, vs new base {rho_new:.5f} -> within-class r {r_new:.4f}; "
      f"new base vs old team {spearmanr(base, old).correlation:.5f}")


def ds(a): return np.sqrt(2) * norm.ppf(a)


def pred(b, a, r, w):
    raw = norm.cdf((w * ds(a) + (1 - w) * ds(b)) / np.sqrt(w * w + (1 - w) ** 2 + 2 * w * (1 - w) * r) / np.sqrt(2))
    ref = (1 - w) * b + w * a
    return ref + K_CAL * (raw - ref)


lines = [f"rho_new {rho_new:.5f} r {r_new:.4f} k {K_CAL}", "base_board AA_board  w=0.15   w=0.25   w=0.35   best_w -> AUC"]
ws = np.linspace(0, 0.8, 81)
for b in (0.8286, 0.8290, 0.8295):
    for a in (0.8226, 0.8235, 0.8245, 0.8260, 0.8276):
        g = [pred(b, a, r_new, w) for w in ws]; j = int(np.argmax(g))
        lines.append(f"{b:.4f}     {a:.4f}   " + "  ".join(f"{pred(b, a, r_new, w):.5f}" for w in (0.15, 0.25, 0.35))
                     + f"   {ws[j]:.2f} -> {g[j]:.5f} (gain {g[j] - b:+.5f})")
print("\n".join(lines)); open(f"data/aa/theory_{TAG}.txt", "w").write("\n".join(lines) + "\n")

n = len(rid); ru, ra = rankdata(base) / n, rankdata(aa) / n
for w in (0.15, 0.25, 0.35):
    p = rankdata((1 - w) * ru + w * ra) / (n + 1)
    s_aa, s_us = spearmanr(p, aa).correlation, spearmanr(p, base).correlation
    assert np.isfinite(p).all() and p.min() > 0 and p.max() < 1
    if s_aa > 0.995:
        print(f"w={w}: Spearman vs AA {s_aa:.5f} > 0.995, NOT written"); continue
    out = f"submission_{TAG}_w{round(w * 100)}.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write("rowid,predicted_probability\n")
        f.writelines(f"{r},{v:.7f}\n" for r, v in zip(rid.tolist(), p))
    check(out)
    print(f"{out}: format OK, Spearman vs AA {s_aa:.5f}, vs base {s_us:.5f}")
