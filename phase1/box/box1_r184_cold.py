#!/usr/bin/env python3
"""box1 R184 (tyler 17:03 + 17:04 amendment + 17:11 handoff): COLD-ONLY SPECIALIST LightGBM on the shipped rg frame set.
SIDE=va: train frames box/work/r84/ready_val (cuts C1..C3, first + day) -> score frame C4 -> pool va_rowidx order
SIDE=d6: ready_d6 (C3..C5) -> C6 score frame -> box5_d6_rows order;  SIDE=ev: ready_sub (C4..C6) -> eval score frame -> eval order (pool ev_rowid)
COLD = users with <= 2 events before the frame's cut: rg 'u_events' (NaN = no events = 0; NaN pattern == u_impr NaN; 26.3 % of pool rows).
Training rows: cold rows only. Rows that sit in both the 'first' and the 'day' file of one cut are kept once (first file wins, as box1_r166_union).
DROPPED columns (user-level, so trees cannot borrow heavy-user splits; tyler: keep h_len + history-taste cols): every u_* (u_impr u_clk
u_events u_ctr u_ev_pd u_gap), uc_* (user click counts), ui_* (user x item exposure / click history), *_unorm (user-vector norms),
o_ex* (user exposure profile), g6_ex* (exposure-group cols).  KEPT: h_* (h_len ...), sim_*, cand_*, item cols, *_dot / *_hdot / *_inorm,
g6_ta* (taste groups), gen_*, ch_*, ev-level aggregates, time cols.
Params = box/rg_params.json (lr .03, 31 leaves, min_data 500, ff .8, bag .8, l2 10). n* = mean best iteration of the 3 leave-one-cut-out inner
folds (early stopping 100, max 3000) on the training cuts only. 4 seeds (0..3; seed / bagging_seed / feature_fraction_seed = s), full cold
training set, predictions rank-averaged over the score frame (all rows scored; the gate uses the cold mask).
Out: box/work/r184/R184_cold_{SIDE}.npy (float64 rank-average in [0,1], target order), R184_coldmask_{SIDE}.npy (bool), dropped/kept col lists."""
import glob, hashlib, json, os, re, time
import lightgbm as lgb, numpy as np, polars as pl
from scipy.stats import rankdata
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
SIDE = os.environ["SIDE"]; NT = int(os.environ.get("NT", 24)); OUT = "box/work/r184"; os.makedirs(OUT, exist_ok=True)
DIR = {"va": "box/work/r84/ready_val", "d6": "box/work/r84/ready_d6", "ev": "box/work/r84/ready_sub"}[SIDE]
P = json.load(open("box/rg_params.json")); P = {k: v for k, v in P.items() if not k.startswith("_")}; P["num_threads"] = NT
DROP_RE = re.compile(r"^(u_|uc_|ui_|o_ex|g6_ex)|_unorm$")
META = {"rowid", "event", "user", "clicked"}
cold = lambda df: (df["u_events"].is_null() | df["u_events"].is_nan() | (df["u_events"] <= 2)).to_numpy()
def read(f): return pl.read_parquet(f)
files = sorted(glob.glob(f"{DIR}/train_*_first_*.parquet")); cuts = [int(os.path.basename(f).split("_")[1]) for f in files]
sf = glob.glob(f"{DIR}/score_*.parquet"); assert len(sf) == 1 and len(cuts) == 3, (sf, cuts)
cols = None; Xs, ys, gs = [], [], []
for c in cuts:
    a = read(f"{DIR}/train_{c}_first_" + os.path.basename(files[0]).split("_first_")[1]); b = read(glob.glob(f"{DIR}/train_{c}_day_*.parquet")[0])
    df = pl.concat([a, b.filter(~pl.col("rowid").is_in(a["rowid"]))], how="vertical_relaxed")
    if cols is None:
        cols = [k for k in df.columns if k not in META and not DROP_RE.search(k)]; dropped = [k for k in df.columns if k not in META and DROP_RE.search(k)]
    m = cold(df); d = df.filter(pl.Series(m))
    Xs.append(d.select(cols).to_numpy().astype(np.float32)); ys.append(d["clicked"].to_numpy().astype(np.int8)); gs.append(np.full(len(d), c))
    say(f"cut {c}: frame rows {len(df):,}, cold {m.mean():.3f} -> {len(d):,} rows, click rate {ys[-1].mean():.4f}")
X = np.concatenate(Xs); y = np.concatenate(ys); g = np.concatenate(gs); del Xs
say(f"train {X.shape}, kept {len(cols)} cols, dropped {len(dropped)}")
open(f"{OUT}/R184_cols_kept.txt", "w").write("\n".join(cols) + "\n"); open(f"{OUT}/R184_cols_dropped.txt", "w").write("\n".join(dropped) + "\n")
best = []
for c in cuts:
    tr, te = g != c, g == c
    m = lgb.train({**P, "seed": 0, "bagging_seed": 0, "feature_fraction_seed": 0}, lgb.Dataset(X[tr], y[tr], free_raw_data=False), 3000,
                  valid_sets=[lgb.Dataset(X[te], y[te])], callbacks=[lgb.early_stopping(100, verbose=False)])
    best.append(m.best_iteration); say(f"inner fold (hold cut {c}): best iteration {m.best_iteration}")
NSTAR = int(round(np.mean(best))); say(f"n* = {NSTAR} (folds {best})")
S = read(sf[0]); Xs_ = S.select(cols).to_numpy().astype(np.float32); cm = cold(S)
preds = []
for s in range(4):
    m = lgb.train({**P, "seed": s, "bagging_seed": s, "feature_fraction_seed": s}, lgb.Dataset(X, y), NSTAR)
    preds.append(rankdata(m.predict(Xs_)) / len(Xs_)); say(f"seed {s} done")
sc = np.mean(preds, 0)
rid = S["rowid"].to_list()
if SIDE == "ev":
    tgt = np.load("adx/pool_rg/pool_r6_rg.npz")["ev_rowid"]; pos = {r: k for k, r in enumerate(tgt)}; idx = np.array([pos[r] for r in rid])
else:
    tr_rid = pl.scan_csv("/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
    rmap = dict(zip(tr_rid.to_list(), range(len(tr_rid))))
    rows = (np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"] if SIDE == "va" else np.load("box/work/walk/d6in/box5_d6_rows.npy")).astype(np.int64)
    pos = {r: k for k, r in enumerate(rows)}; idx = np.array([pos.get(rmap[r], -1) for r in rid])
keep = idx >= 0; n = len(tgt) if SIDE == "ev" else len(rows)
out = np.full(n, np.nan); out[idx[keep]] = sc[keep]; msk = np.zeros(n, bool); msk[idx[keep]] = cm[keep]
nmiss = int(np.isnan(out).sum()); say(f"{nmiss} target rows not in the rg score frame (rg coverage gap) -> score 0.5, cold mask False (never replaced)")
assert nmiss < 200; out[np.isnan(out)] = 0.5
np.save(f"{OUT}/R184_cold_{SIDE}.npy", out); np.save(f"{OUT}/R184_coldmask_{SIDE}.npy", msk)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
say(f"R184 {SIDE}: {n:,} rows, cold frac {msk.mean():.3f}, n* {NSTAR}, md5 score {md5(f'{OUT}/R184_cold_{SIDE}.npy')} mask {md5(f'{OUT}/R184_coldmask_{SIDE}.npy')}")
if SIDE == "va":
    from sklearn.metrics import roc_auc_score as A
    yv = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"]; say(f"sanity (not a gate read): standalone AUC all {A(yv, out):.5f}, within cold rows {A(yv[msk], out[msk]):.5f}")
