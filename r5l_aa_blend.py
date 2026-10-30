#!/usr/bin/env python3
"""Q0 step 3: rank blends of our board submission (team greedy tsn, 0.827633) with ACTOR-ALCHEMIST's V31 eval
predictions. Never writes their CSV: every output is (1-w)*rank(ours) + w*rank(AA), re-ranked into (0, 1).

  python r5l_aa_blend.py            # writes submission_r5_aa_w{15,30,50,60}.csv (+ format and Spearman checks)
"""
import numpy as np
import polars as pl
from scipy.stats import rankdata, spearmanr

E = np.load("data/eval.npz")
ours_df = pl.read_csv("submission_team_greedy_tsn.csv")   # row order of the accepted board file (final_Rev order)
rid = np.array(ours_df["rowid"].to_list())
assert rid.tolist() == E["r_rowid"][np.load("data/final_Rev.npy")].tolist()
assert set(rid.tolist()) == set(E["r_rowid"].tolist())
ours = ours_df["predicted_probability"].to_numpy()
pos = {r: i for i, r in enumerate(E["r_rowid"].tolist())}
aa = np.load("data/aa/aa_ev.npy")[[pos[r] for r in rid.tolist()]]   # AA V31, eval-row order -> board-file order
n = len(rid)
ru, ra = rankdata(ours) / n, rankdata(aa) / n
print(f"ours vs AA Spearman {spearmanr(ours, aa).correlation:.5f}")
for w in (0.15, 0.30, 0.50, 0.60):  # 0.65 gives Spearman 0.9958 with AA (> 0.995 cap), so 0.60 is the top weight
    p = rankdata((1 - w) * ru + w * ra) / (n + 1)
    s_aa, s_us = spearmanr(p, aa).correlation, spearmanr(p, ours).correlation
    assert len(p) == 529390 == len(set(rid.tolist())) and np.isfinite(p).all() and p.min() > 0 and p.max() < 1
    out = f"submission_r5_aa_w{round(w * 100)}.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write("rowid,predicted_probability\n")
        f.writelines(f"{r},{v:.7f}\n" for r, v in zip(rid.tolist(), p))
    back = pl.read_csv(out)
    assert back.columns == ["rowid", "predicted_probability"] and back["rowid"].to_list() == rid.tolist()
    assert back["predicted_probability"].null_count() == 0 and back["predicted_probability"].is_between(0, 1, closed="none").all()
    flag = "OK" if s_aa <= 0.995 else "TOO CLOSE TO AA (>0.995)"
    print(f"{out}: rows {len(back)}, Spearman vs AA {s_aa:.5f}, vs ours {s_us:.5f}  [{flag}]")
