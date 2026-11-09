# box2 R171: rglgb@C6 (seed 0) and rggen@C6 (gen_p fit at C6) in box5_d6_rows (dec258b6) order; mia 11:28 asserts
import hashlib, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score as A
H = "/home/dcvetkovic/work/perftest/job_r163"; C = "/home/dcvetkovic/work/perftest/combo_in"; C6, C7 = 1737849600, 1737936000
assert hashlib.md5(open(f"{C}/box5_d6_rows.npy", "rb").read()).hexdigest().startswith("dec258b6")
rows = np.load(f"{C}/box5_d6_rows.npy").astype(np.int64)
T = np.load("/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/data/train.npz"); ts = T["e_ts"][T["r_ev"]]; y = T["r_click"][rows].astype(int)
assert ((ts[rows] >= C6) & (ts[rows] < C7)).all(), "d6 rows outside [C6, C7)"
csv = pl.scan_csv(f"{H}/rg/train.csv", schema_overrides={"rowid": pl.String}).select("rowid", "clicked").collect()
rid = csv["rowid"].to_numpy().astype(str); assert (csv["clicked"].to_numpy()[rows] == y).all(), "train.csv order != train.npz labels"
keys = pl.DataFrame({"rowid": rid[rows]})
def put(df, col, name):
    p = keys.join(df.select(pl.col("rowid").cast(pl.String), pl.col(col)), on="rowid", how="left")[col].to_numpy().astype(float)
    miss = int(np.isnan(p).sum()); assert miss <= 70, f"{name}: {miss} rows missing (the known 7-event tie-break is 70)"
    p = np.where(np.isnan(p), np.nanmedian(p), p); np.save(f"{H}/{name}.npy", p)
    print(f"{name}: {len(p):,} rows (box5_d6_rows order), {miss} tie rows median-filled, AUC on d6 labels {A(y, p):.5f}, md5 {hashlib.md5(open(f'{H}/{name}.npy','rb').read()).hexdigest()[:8]}")
put(pl.read_parquet(f"{H}/preds/d6_d3_s0.parquet"), "pred", "box2_rglgb_c6_va")
put(pl.read_parquet(f"{H}/rg/data/feat/gen_1737849600.parquet"), "gen_p", "box2_rggen_c6_va")
