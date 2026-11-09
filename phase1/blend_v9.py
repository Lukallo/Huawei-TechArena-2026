import numpy as np, polars as pl, glob
from scipy.stats import rankdata
E = np.load("data/eval.npz"); rows = np.load("data/final_Rev.npy")
fs = sorted(glob.glob("data/nn_ev_seed*.npy")); print("seeds:", fs)
nn_r = np.mean([rankdata(np.load(f)) for f in fs], 0)
nn = pl.DataFrame({"rowid": E["r_rowid"][rows], "nn": rankdata(nn_r) / len(nn_r)})
lg = pl.read_csv("submission_v6_bag.csv").rename({"predicted_probability": "lg"})
j = lg.join(nn, on="rowid", how="inner"); assert j.height == 529390
p = 0.35 * j["nn"].to_numpy() + 0.65 * rankdata(j["lg"].to_numpy()) / j.height
p = (p - p.min()) / (p.max() - p.min())
out = pl.DataFrame({"rowid": j["rowid"], "predicted_probability": p})
ev_ids = pl.scan_csv("evaluation.csv").select("rowid").collect()["rowid"]
assert set(ev_ids.to_list()) == set(out["rowid"].to_list()) and out["rowid"].n_unique() == 529390 and np.isfinite(p).all()
assert p.min() >= 0 and p.max() <= 1
out.write_csv("submission_v9_nnbag35.csv")
v8 = pl.read_csv("submission_v8_lgbm70.csv").join(out, on="rowid")
print("wrote submission_v9_nnbag35.csv; rank corr with v8:",
      round(float(np.corrcoef(v8["predicted_probability"].rank().to_numpy(), v8["predicted_probability_right"].rank().to_numpy())[0, 1]), 5))
