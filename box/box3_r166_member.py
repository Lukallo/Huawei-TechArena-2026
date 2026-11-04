#!/usr/bin/env python3
"""box3 R166 (Marsellus 08:08): rgxg6 member + per-frame POSTERIOR features (f24 / R102 / W6b at each frame's own cut).
Frames = rgxg6cv on box-results (train cuts C1 / C2 / C3, 'day' + 'first', score = C4 val frame); rows mapped to train.npz via
box5_rg_train_rowid (box/work/r166/frames/*_trainrow.npy). LightGBM = box/rg_params.json, fixed rounds (no val selection).
POST=0: control (the rgxg6 recipe on these frames). POST=1: + posterior cols, each a lookup by (frame cut, train row):
  train frame at cut Ck: magpie_frame_c{k}_{f24,r102}.npy / wolf_frame_c{k}_w6b.npy aligned to magpie_frame_c{k}_rows (events in [Ck, Ck+1d))
  score frame (C4 val): the shipped val columns fm_f24_va / r102_va / wolf_w6b_va (pool va order, = the C4 builds)
Writes box/work/r166/out/r166_post{POST}_seed{SEED}_va.npy in pool va_rowidx order (missing score rows -> median, as box1).
  POST=1 SEED=0 NT=12 python box/box3_r166_member.py
"""
import glob, json, os
import numpy as np, polars as pl, lightgbm as lgb
from sklearn.metrics import roc_auc_score
POST, SEED, NT = int(os.environ.get("POST", 0)), int(os.environ.get("SEED", 0)), int(os.environ.get("NT", 12))
W6B = int(os.environ.get("W6B", 1))                                 # W6B=0: f24 + R102 only (until wolf posts)
F = "box/work/r166/frames"; OUT = "box/work/r166/out"; os.makedirs(OUT, exist_ok=True)
T0, DAY = 1737331200, 86400
ld = lambda p: np.load(p).astype(np.float64).ravel()
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]
def post_cols(cut, trow):
    """posterior features for train rows trow at frame cut `cut` (seconds)."""
    if cut == T0 + 4 * DAY:                                       # score frame: shipped C4 val columns, pool order
        idx = pd_index(vri, trow); cols = [ld("box/work/box3/c13in/fm_f24_va.npy"), ld("box/work/r102/r102_va.npy")] + ([ld("box/work/w6b/wolf_w6b_va.npy")] if W6B else [])
        return np.column_stack([np.where(idx >= 0, c[np.maximum(idx, 0)], np.nan) for c in cols])
    k = (cut - T0) // DAY; P = os.environ.get("POSTDIR", "box/work/r166/post")
    rows = np.load(f"{P}/magpie_frame_c{k}_rows.npy")
    cols = [ld(f"{P}/magpie_frame_c{k}_f24.npy"), ld(f"{P}/magpie_frame_c{k}_r102.npy")] + ([ld(f"{P}/wolf_frame_c{k}_w6b.npy")] if W6B else [])
    idx = pd_index(rows, trow); assert (idx >= 0).all(), f"cut C{k}: {(idx < 0).sum()} frame rows not in magpie's rows"
    return np.column_stack([c[idx] for c in cols])
def pd_index(keys, q):
    o = np.argsort(keys, kind="stable"); p = np.searchsorted(keys[o], q); p = np.minimum(p, len(keys) - 1)
    hit = keys[o][p] == q; return np.where(hit, o[p], -1)
def frame(path):
    df = pl.read_parquet(path); cols = [c for c in df.columns if c not in ("rowid", "event", "user", "clicked")]
    X = df.select(cols).to_numpy().astype(np.float32); y = df["clicked"].to_numpy(); tr = np.load(path.replace(".parquet", "_trainrow.npy"))
    cut = int(os.path.basename(path).split("_")[2]) if "_train_" in path else T0 + 4 * DAY
    if POST: X = np.hstack([X, post_cols(cut, tr).astype(np.float32)])
    return X, y, tr
Xs, ys = [], []
KIND = os.environ.get("KIND", "all")   # day = day frames only (magpie posteriors cover [Ck, Ck+1d) only)
for f in sorted(glob.glob(f"{F}/rgxg6cv_train_*.parquet")):
    if KIND == "day" and "_day_" not in f: continue
    X, y, _ = frame(f); Xs.append(X); ys.append(y); print(f.split("/")[-1], X.shape, flush=True)
X, y = np.concatenate(Xs), np.concatenate(ys); del Xs
Xv, yv, trv = frame(glob.glob(f"{F}/rgxg6cv_score_*.parquet")[0])
P = json.load(open("box/rg_params.json")); R_ = P.pop("_rounds"); P.pop("_seed_keys", None)
P.update(seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, num_threads=NT, verbose=-1)
LEAVES = int(os.environ.get("LEAVES", P["num_leaves"])); P["num_leaves"] = LEAVES   # 2nd leaf setting (Marsellus 08:29)
m = lgb.train(P, lgb.Dataset(X, y), R_)
pv = m.predict(Xv)
print(f"R166 {KIND} POST {POST} leaves {LEAVES} seed {SEED}: score-frame AUC {roc_auc_score(yv, pv):.5f}", flush=True)
idx = pd_index(trv, vri); out = np.where(idx >= 0, pv[np.maximum(idx, 0)], np.nan); out = np.where(np.isnan(out), np.nanmedian(out), out)
np.save(f"{OUT}/r166_{KIND}_post{POST}{'w' if POST and W6B else ''}_L{LEAVES}_seed{SEED}_va.npy", out.astype(np.float32))
if POST: k_ = 3 if W6B else 2; imp = m.feature_importance("gain"); print("posterior cols gain share (f24, r102[, w6b]):", np.round(imp[-k_:] / imp.sum(), 4), flush=True)
