"""Round 6, Fable H1: score the Russ-YANG lineage (data/rg/repo, rebuilt at our VAL_DAY=4 cutoff) against our pool.

Reads their val outputs (LightGBM val_pred + choice-head seeds, rowid keyed), rank-blends them 0.7 choice / 0.3 LightGBM
as their v9/v10 did, maps rowids to our train-row order (data/ovn_Rva.npy) and writes GBDT-style families for
r6_team_greedy.py EXTRA: data/pt2rg{lgb,ch,bl}_pva_bag.npy + _Rva.npy. Prints standalone AUC and Spearman vs r6_kw.

  python r6_rg_eval.py
"""
import glob

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

D = "data"
RG = f"{D}/rg/repo/data/feat"
VC = 1737676800

rid = (pl.scan_csv(f"{D}/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid")
       .collect(engine="streaming")["rowid"])
pos = pl.DataFrame({"rowid": rid, "r": np.arange(len(rid))})
Rva = np.load(f"{D}/ovn_Rva.npy"); yva = np.load(f"{D}/ovn_yva.npy")


def to_ours(df, col):
    """Their rowid-keyed scores -> array in ovn_Rva order (NaN where they have no row)."""
    m = df.join(pos, on="rowid", how="inner")
    out = np.full(len(rid), np.nan); out[m["r"].to_numpy()] = m[col].to_numpy()
    return out[Rva]


rk = lambda a: pl.Series(a).rank().to_numpy() / len(a)
lgb = to_ours(pl.read_parquet(f"{RG}/val_pred_rg4_{VC}.parquet"), "pred")
ch_files = sorted(glob.glob(f"{RG}/choice_rg4_val_{VC}_*_s*.parquet"))
fams = {"lgb": lgb}
if ch_files:   # the choice head can be missing (it needs ~10 GB); then score LightGBM alone
    ch = np.mean([rk(to_ours(pl.read_parquet(f), "p_choice")) for f in ch_files], 0)
    fams.update(ch=ch, bl=0.7 * rk(ch) + 0.3 * rk(lgb))
print(f"choice seeds: {len(ch_files)}; missing rows lgb {np.isnan(lgb).sum()}")

kw = np.load(f"{D}/r6_kw_va.npy")                       # team blend, on the greedy's kept rows
keep = np.isin(Rva, np.load(f"{D}/luka_v94/data/s4_Rva.npy")) if len(kw) != len(Rva) else np.ones(len(Rva), bool)
ev = np.load(f"{D}/train.npz")["r_ev"][Rva]
for n, p in fams.items():
    ok = ~np.isnan(p)
    g = spearmanr(p[keep], kw)[0]
    # within-event Spearman: rank inside each event, then correlate
    df = pl.DataFrame({"e": ev[keep], "a": p[keep], "b": kw})
    w = df.with_columns(ra=pl.col("a").rank().over("e"), rb=pl.col("b").rank().over("e"))
    wi = np.corrcoef(w["ra"].to_numpy(), w["rb"].to_numpy())[0, 1]
    print(f"{n:4s} AUC {roc_auc_score(yva[ok], p[ok]):.5f} | Spearman vs kw: global {g:.4f}, within-event {wi:.4f}")
    np.save(f"{D}/pt2rg{n}_pva_bag.npy", np.nan_to_num(p, nan=np.nanmean(p)))
    np.save(f"{D}/pt2rg{n}_Rva.npy", Rva)
print("wrote data/pt2rg{lgb,ch,bl}_pva_bag.npy (+ _Rva) for r6_team_greedy.py EXTRA")
