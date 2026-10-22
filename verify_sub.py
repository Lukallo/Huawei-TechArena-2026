import sys, numpy as np, polars as pl
path, ref = sys.argv[1], sys.argv[2]
e = pl.scan_csv("evaluation.csv").select("rowid").collect()["rowid"]
s = pl.read_csv(path); p = s["predicted_probability"].to_numpy()
assert s.height == 529390 and s["rowid"].n_unique() == 529390 and set(e.to_list()) == set(s["rowid"].to_list())
assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
r = pl.read_csv(ref).join(s, on="rowid")
print(f"verified {path}; rank corr with {ref}: {np.corrcoef(r['predicted_probability'].rank().to_numpy(), r['predicted_probability_right'].rank().to_numpy())[0, 1]:.5f}")
