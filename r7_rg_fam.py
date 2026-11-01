"""Round 7: a Russ-YANG-style val prediction parquet (rowid, pred) -> r6_team_greedy.py EXTRA family files
data/pt2{NAME}_pva_bag.npy + _Rva.npy, in ovn_Rva order (same mapping as r6_rg_eval.py). Prints AUC and Spearman
against rglgb seed 0 and kw.
  python r7_rg_fam.py VALPRED.parquet NAME
"""
import sys

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

D = "data"
src, name = sys.argv[1], sys.argv[2]
rid = (pl.scan_csv(f"{D}/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid")
       .collect(engine="streaming")["rowid"])
pos = pl.DataFrame({"rowid": rid, "r": np.arange(len(rid))})
Rva = np.load(f"{D}/ovn_Rva.npy"); yva = np.load(f"{D}/ovn_yva.npy")
m = pl.read_parquet(src).join(pos, on="rowid", how="inner")
out = np.full(len(rid), np.nan); out[m["r"].to_numpy()] = m["pred"].to_numpy(); p = out[Rva]
ok = ~np.isnan(p)
print(f"{name}: missing {(~ok).sum()} | AUC {roc_auc_score(yva[ok], p[ok]):.5f}")
ev = np.load(f"{D}/train.npz")["r_ev"][Rva]
for ref in ["pt2rglgb"]:
    r = np.load(f"{D}/{ref}_pva_bag.npy")
    w = pl.DataFrame({"e": ev, "a": p, "b": r}).with_columns(ra=pl.col("a").rank().over("e"), rb=pl.col("b").rank().over("e"))
    print(f"  within-event Spearman vs {ref}: {np.corrcoef(w['ra'].to_numpy(), w['rb'].to_numpy())[0, 1]:.4f}")
np.save(f"{D}/pt2{name}_pva_bag.npy", np.nan_to_num(p, nan=np.nanmean(p)))
np.save(f"{D}/pt2{name}_Rva.npy", Rva)
print(f"wrote data/pt2{name}_pva_bag.npy (+ _Rva)")
