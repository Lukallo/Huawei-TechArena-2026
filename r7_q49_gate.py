#!/usr/bin/env python3
"""Round 7 R5 (Q49) step 0: do differently estimated factors decorrelate from WALS? At the VAL cutoff (24 Jan) fit
Russ-YANG bpmf.py (Gibbs on the WALS likelihood, tau 0.01 = their best) and two WALS variants (rank 16; rank 9 with
other seeds), score the raw dot on the val frame rows, and print AUC and within-event Spearman against wals9_dotavg
(the rg frame column). Q49 pass bar: within-event Spearman <= 0.95.
  python r7_q49_gate.py
Writes data/rg/repo/data/feat/q49_val.parquet (rowid + scores) for later use.
"""
import os
import sys
import time

import numpy as np

RG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rg", "repo")
os.chdir(RG); sys.path.insert(0, RG)
import polars as pl  # noqa: E402

from bpmf import bpmf  # noqa: E402
from common import auc, load_tables  # noqa: E402
from features import Context  # noqa: E402
from wals import wals  # noqa: E402

C = 1737676800
t0 = time.time()
ctx = Context(*load_tables())
rows_past = ctx.rows.filter(pl.col("ts") < C); clicks = ctx.clicks.filter(pl.col("ts") < C)
nu, ni = int(ctx.events["user"].max()) + 1, int(ctx.rows["item"].max()) + 1
fr = pl.read_parquet(f"data/feat/rg4_{C}_val_0.parquet", columns=["rowid", "event", "user", "item", "clicked",
                                                                   "wals9_dotavg", "wals9_dot", "wals8b_dotavg"])
del ctx
u, it = fr["user"].to_numpy(), fr["item"].to_numpy(); y = fr["clicked"].to_numpy()
dot = lambda f: np.einsum("ij,ij->i", f[0][u], f[1][it])
S = {}
print(f"loaded ({time.time() - t0:.0f}s)", flush=True)
for tau in (0.01, 0.03):
    S[f"bpmf9_t{tau}"], _ = bpmf(clicks, rows_past, nu, ni, k=9, alpha=600.0, beta=1000.0, tau=tau, seed=0, pairs=(u, it))
    print(f"bpmf tau {tau} done ({time.time() - t0:.0f}s)", flush=True)
S["wals16"] = dot(wals(clicks, rows_past, nu, ni, 16, 600.0, 1000.0, seed=11))
S["wals9_s67"] = np.mean([dot(wals(clicks, rows_past, nu, ni, 9, 600.0, 1000.0, seed=s)) for s in (6, 7)], 0)
print(f"wals variants done ({time.time() - t0:.0f}s)", flush=True)


def wspear(a, b):
    w = pl.DataFrame({"e": fr["event"], "a": a, "b": b}).with_columns(ra=pl.col("a").rank().over("e"), rb=pl.col("b").rank().over("e"))
    return np.corrcoef(w["ra"].to_numpy(), w["rb"].to_numpy())[0, 1]


ref = fr["wals9_dotavg"].to_numpy()
print(f"{'wals9_dotavg':14s} AUC {auc(y, ref):.5f}")
for n, s in S.items():
    print(f"{n:14s} AUC {auc(y, s):.5f} | within-event Spearman vs wals9_dotavg {wspear(s, ref):.4f}, "
          f"vs wals8b_dotavg {wspear(s, fr['wals8b_dotavg'].to_numpy()):.4f}  -> {'PASS' if wspear(s, ref) <= 0.95 else 'fail'} (<= 0.95)")
fr.select("rowid").with_columns(**{n: pl.Series(s) for n, s in S.items()}).write_parquet("data/feat/q49_val.parquet")
