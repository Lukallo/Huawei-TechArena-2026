#!/usr/bin/env python3
"""R94 (box5): rg feature-BLOCK ablation on box1's model-ready val frames (r84v_*: rowid, event, user, clicked + the 277 rgxg6 cols).
The rg LightGBM recipe exactly (box/rg_params.json = Russ-YANG T.PARAMS, 1200 rounds; seed keys seed / bagging_seed / feature_fraction_seed),
one model per arm: 'base' (all cols) or 'drop:<block>'. Same seed for every arm (paired). Frame AUC at 400 / 800 / 1200 rounds;
pool-order val file for pretest. Blocks (by column-name prefix / suffix):
  ctx time_bucket, day_type, hour, since_cut | hist h_* | cand cand_* | sim sim_* | itm i_* | icnt ic_* | usr u_* + uc_* | ui ui_* |
  svd svd<k>_* | svdi svdi* | als als* | wals wals* | ch ch_* | gen gen_* | rgx o_* | g6ex g6_ex* | g6ta g6_ta* |
  evagg every event-aggregate column (suffix _dev / _rk / _evmax / _evstd / _evmean / _gapmax / _dmax) across blocks
  ARMS=base,drop:gen SEED=0 FR=../box5_dl/r84r/x OUT=box/work/box5_r94 python box/box5_r94_ablate.py
"""
import glob
import json
import os
import re
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
FR, OUT, SEED = os.environ["FR"], os.environ.get("OUT", "box/work/box5_r94"), int(os.environ.get("SEED", 0)); os.makedirs(OUT, exist_ok=True)
ARMS = os.environ["ARMS"].split(",")
P = json.load(open("box/rg_params.json")); ROUNDS = int(P.pop("_rounds")); P.pop("_seed_keys", None)
P.update(num_threads=int(os.environ.get("NT", 16)), seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED)
meta = ["rowid", "event", "user", "clicked"]
BLOCKS = {"ctx": r"^(time_bucket|day_type|hour|since_cut)$", "hist": r"^h_", "cand": r"^cand_", "sim": r"^sim_", "itm": r"^i_", "icnt": r"^ic_",
          "usr": r"^(u_|uc_)", "ui": r"^ui_", "svd": r"^svd\d", "svdi": r"^svdi", "als": r"^als", "wals": r"^wals", "ch": r"^ch_", "gen": r"^gen_",
          "rgx": r"^o_", "g6ex": r"^g6_ex", "g6ta": r"^g6_ta", "evagg": r"_(dev|rk|evmax|evstd|evmean|gapmax|dmax)$"}
trf = sorted(glob.glob(f"{FR}/train_*_1737676800.parquet")); assert len(trf) == 6
te = pl.read_parquet(f"{FR}/score_1737676800_val_0.parquet"); cols = [c for c in te.columns if c not in meta]
X = np.vstack([pl.read_parquet(f).select(cols).to_numpy().astype(np.float32) for f in trf])
y = np.concatenate([pl.read_parquet(f, columns=["clicked"])["clicked"].to_numpy() for f in trf])
xte = te.select(cols).to_numpy().astype(np.float32); yte = te["clicked"].to_numpy()
say(f"train {X.shape}, test {xte.shape}; blocks: " + ", ".join(f"{b} {sum(bool(re.search(r, c)) for c in cols)}" for b, r in BLOCKS.items()))
for arm in ARMS:
    o = f"{OUT}/{arm.replace(':', '_')}_s{SEED}.json"
    if os.path.exists(o):
        continue
    drop = set() if arm == "base" else {j for j, c in enumerate(cols) if re.search(BLOCKS[arm.split(":")[1]], c)}
    keep = [j for j in range(len(cols)) if j not in drop]
    d = lgb.Dataset(X[:, keep], y, free_raw_data=True, params={"verbose": -1, "num_threads": P["num_threads"]})
    m = lgb.train(P, d, ROUNDS)
    auc = {n: float(roc_auc_score(yte, m.predict(xte[:, keep], num_iteration=n))) for n in (400, 800, ROUNDS)}
    p = m.predict(xte[:, keep]); te.select("rowid").with_columns(pred=pl.Series(p)).write_parquet(o.replace(".json", ".parquet"))
    json.dump({"arm": arm, "seed": SEED, "n_drop": len(drop), "n_keep": len(keep), "auc": auc}, open(o, "w"))
    say(f"ARM {arm:12s} s{SEED}: dropped {len(drop):3d}, kept {len(keep)}; frame AUC @400 {auc[400]:.5f} @800 {auc[800]:.5f} @{ROUNDS} {auc[ROUNDS]:.5f}")
