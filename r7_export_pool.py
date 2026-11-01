"""Export the submission_r6_rg.csv blend pool for a teammate: every family the r6_rg greedy picked, aligned and ready to
blend. Builds the family dict exactly as r6_team_greedy.py does (same EXTRA/DROP as logs_r6/rg_driver3.sh), then writes
  out/pool_r6_rg.npz : y_va, va_rowidx (train-row index per val row), ev_rowid (eval rowid per eval row),
                       va_<fam>, ev_<fam> for each family (float32, raw scores; the greedy rank-normalises)
  out/pool_r6_rg.json: greedy weights, held-out numbers, how to reproduce the CSV
  python r7_export_pool.py OUTDIR
"""
import json, os, sys
import numpy as np
os.environ["EXTRA"] = ("tsfxw14g:pt2wbx14g:data/l1/tsfxw14g_ev.npy,tsfx20g:pt2tsx20g:data/l1/tsfx20g_ev.npy,"
                       "tsfx16g:pt2tsx16g:data/l1/tsfx16g_ev.npy,lsfx24g:pt2lsx24g:data/l1/lsfx24g_ev.npy,"
                       "rglgb:pt2rglgb:data/rglgb_ev.npy")
os.environ["DROP"] = "tsfx24s34g,mnlx_tsf_k24_seed2,mnlx_tsf_k24_seed3,mnlx_warm_k14_seed1,bcex_warm,mnlx_warm_k16,mnlx_lsf_k16"
src = open("r6_team_greedy.py", encoding="utf8").read().split("names = list(fams)")[0]
g = {"__name__": "export"}; exec(src, g)
W = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
     'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
fams, keep = g["fams"], g["keep"]
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
arr = {"y_va": g["y"].astype(np.int8), "va_rowidx": g["mR"][keep], "ev_rowid": g["my_rid"].astype("U40")}
for n in W:
    arr[f"va_{n}"] = np.asarray(fams[n][0], np.float32); arr[f"ev_{n}"] = np.asarray(fams[n][1], np.float32)
np.savez_compressed(f"{out}/pool_r6_rg.npz", **arr)
json.dump({"weights": W, "blend": "rank-normalise each family (rank/len), weighted mean with these integer weights, "
           "then rank again -> predicted_probability (this reproduces submission_r6_rg.csv)",
           "val_split": "VAL_DAY=4: each user's first event in days 4-7, labels only before 24 Jan; rows = greedy kept rows",
           "held_out": "4 event folds, team 0.81747 full-val; +0.00139 over the kl24 pool (4/4); board 0.830878",
           "rglgb": "Russ-YANG/hw_comp LightGBM rebuilt by us at our cutoff (val 0.81156); no competitor files used"},
          open(f"{out}/pool_r6_rg.json", "w"), indent=1)
print({k: v.shape for k, v in arr.items()})
