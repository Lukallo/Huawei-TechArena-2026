# box2 R170: rglgb@C3 (seed 0 binary rg4 pred) and rggen@C3 (gen_p fit at C3), in box3_c3_rows (a75a00e6) order
import hashlib, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score as A
H = "/home/dcvetkovic/work/perftest/job_r163"; C = "/home/dcvetkovic/work/perftest/combo_in"
assert hashlib.md5(open(f"{C}/box3_c3_rows.npy", "rb").read()).hexdigest().startswith("a75a00e6")
rows = np.load(f"{C}/box3_c3_rows.npy").astype(np.int64); y = np.load(f"{C}/box3_c3_y.npy").astype(int); assert len(rows) == len(y)
rid = pl.scan_csv(f"{H}/rg/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy().astype(str)
keys = pl.DataFrame({"rowid": rid[rows]})
_clk = pl.scan_csv(f"{H}/rg/train.csv").select("clicked").collect()["clicked"].to_numpy()   # oldboy 11:07 (b): train.csv order -> labels
assert (_clk[rows] == y).all(), "train.csv clicked at box3_c3_rows != box3_c3_y (row-order mismatch)"
def put(df, col, name):
    p = keys.join(df.select(pl.col("rowid").cast(pl.String), pl.col(col)), on="rowid", how="left")[col].to_numpy().astype(float)
    miss = int(np.isnan(p).sum()); assert miss <= 150, f"{name}: {miss} rows missing"
    p = np.where(np.isnan(p), np.nanmedian(p), p); np.save(f"{H}/{name}.npy", p)
    print(f"{name}: {len(p):,} rows (box3_c3_rows order), {miss} tie-break rows median-filled, AUC on box3_c3_y {A(y, p):.5f}, md5 {hashlib.md5(open(f'{H}/{name}.npy','rb').read()).hexdigest()[:8]}")
put(pl.read_parquet(f"{H}/preds/c3_d3_s0.parquet"), "pred", "box2_rglgb_c3_va")
put(pl.read_parquet(f"{H}/rg/data/feat/gen_1737590400.parquet"), "gen_p", "box2_rggen_c3_va")
