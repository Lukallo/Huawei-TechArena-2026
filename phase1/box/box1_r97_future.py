#!/usr/bin/env python3
"""box1 R97 FUTURE-CLICK TARGET (Marsellus 21:31): the rg LightGBM (box/rg_params.json, 1200 rounds) on the model-ready r84v_ val
frames, but each TRAIN row relabelled y_F = 1 if the user clicks this item in any LATER event in (t, t+D] (slate click of that later
event, or the item appearing in a later event's history with h_ts in (t, t+D]); the current event's own click does not count.
Rows whose window crosses the frame's label end (C4 = 1737676800 for all val train frames) are dropped. Score the val frame as usual.
  D_H=6 SEED=0 python box/box1_r97_future.py      -> box/work/r97/r97_D{D}_va_seed{s}.npy (pool va_rowidx order)
"""
import os, json, glob, time, numpy as np, polars as pl, lightgbm as lgb
from sklearn.metrics import roc_auc_score
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
D = int(os.environ.get("D_H", 6)) * 3600; SEED = int(os.environ.get("SEED", 0)); MODE = os.environ.get("MODE", "val"); NI = 50000
END = 1737676800 if MODE == "val" else 1737936000
FR = "box/work/r84/ready_val" if MODE == "val" else "box/work/r84/ready_sub"; OUT = "box/work/r97"; os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"]
rid = pl.scan_csv("/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
pos = pl.DataFrame({"rowid": rid, "r": np.arange(len(rid))})
# all click instances (user, item, time): slate clicks + history entries (deduped), only up to END
hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hi = T["h_item"].astype(np.int64); ht = T["h_ts"]
cu = np.r_[r_u[r_c == 1], hu]; ci = np.r_[r_i[r_c == 1], hi]; ct = np.r_[ets[r_ev[r_c == 1]], ht]
m = ct < END; key = np.unique(np.c_[cu[m] * NI + ci[m], ct[m]], axis=0)       # sorted by (pair, time)
kp, kt = key[:, 0], key[:, 1]
def future(pair, t):  # any click of pair in (t, t+D]
    a = np.searchsorted(kp, pair, "left"); b = np.searchsorted(kp, pair, "right")
    out = np.zeros(len(pair), bool)
    for lo in range(0, len(pair), 2_000_000):
        sl = slice(lo, lo + 2_000_000); A, B, tt = a[sl], b[sl], t[sl]
        # first click time > t within the pair's run: searchsorted on the combined key (pair*2^32 + time)
        comb = kp * (1 << 32) + kt
        j = np.searchsorted(comb, pair[sl] * (1 << 32) + tt, "right")
        ok = j < len(kp); jj = np.minimum(j, len(kp) - 1)
        out[sl] = ok & (kp[jj] == pair[sl]) & (kt[jj] <= tt + D)
    return out
TGT = os.environ.get("TARGET", "future")
if TGT == "reshow":   # every slate showing (user, item, event time, click) < END, sorted by (pair, time)
    sm = ets[r_ev] < END; spair = r_u[sm] * NI + r_i[sm]; stime = ets[r_ev[sm]]; sclk = r_c[sm]
    o = np.lexsort((stime, spair)); sp, st, sc = spair[o], stime[o], sclk[o]; scomb = sp * (1 << 32) + st
cols = None; Xs, ys = [], []
for f in sorted(glob.glob(f"{FR}/train_*.parquet")):
    df = pl.read_parquet(f); cols = cols or [c for c in df.columns if c not in ("rowid", "event", "user", "clicked")]
    R = df.select("rowid").join(pos, on="rowid", how="left")["r"].to_numpy().astype(np.int64)
    t = ets[r_ev[R]]
    if TGT == "reshow":   # next later SHOWING of this (user, item) before END; label = clicked at that showing
        pr = r_u[R] * NI + r_i[R]; j = np.searchsorted(scomb, pr * (1 << 32) + t, "right"); jj = np.minimum(j, len(sp) - 1)
        keep = (j < len(sp)) & (sp[jj] == pr) & (st[jj] < END); y = sc[jj].astype(bool)
    else:
        keep = t + D < END
        y = future(r_u[R] * NI + r_i[R], t)
    Xs.append(df.select(cols).to_numpy().astype(np.float32)[keep]); ys.append(y[keep].astype(np.int8))
    say(f"{os.path.basename(f)}: {keep.sum():,}/{len(keep):,} rows kept, y_F rate {y[keep].mean():.4f} (current-click rate {df['clicked'].to_numpy()[keep].mean():.4f})")
X = np.concatenate(Xs); y = np.concatenate(ys); del Xs, ys
va = pl.read_parquet(glob.glob(f"{FR}/score_*.parquet")[0]); Xv = va.select(cols).to_numpy().astype(np.float32); yv = va["clicked"].to_numpy()
P = json.load(open("box/rg_params.json")); R_ = P.pop("_rounds"); P.pop("_seed_keys"); P.update(seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, num_threads=int(os.environ.get("NT", 16)))
m = lgb.train(P, lgb.Dataset(X, y), R_); p = m.predict(Xv)
if MODE != "val":
    E = np.load("data/eval.npz"); er = pl.DataFrame({"rowid": E["r_rowid"].astype(str)})
    pe = er.join(pl.DataFrame({"rowid": va["rowid"].cast(pl.String), "p": p}), on="rowid", how="left")["p"].to_numpy().astype(float)
    assert not np.isnan(pe).any(); np.save(f"{OUT}/r97_{TGT if TGT == 'reshow' else 'D' + str(D // 3600)}_ev_seed{SEED}.npy", pe); say(f"FINAL R97 D={D // 3600}h seed {SEED}: ev saved (eval r_rowid order)"); raise SystemExit
say(f"R97 D={D // 3600}h seed {SEED}: frame AUC vs the current click {roc_auc_score(yv, p):.5f} (train y_F rate {y.mean():.4f})")
# pool va_rowidx order (70 missing rows median-filled, as osprey_r84)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); keys = pl.DataFrame({"rowid": rid.to_numpy()[Z["va_rowidx"]].astype(str)})
pp = keys.join(pl.DataFrame({"rowid": va["rowid"], "p": p}), on="rowid", how="left")["p"].to_numpy().astype(float); pp = np.where(np.isnan(pp), np.nanmedian(pp), pp)
np.save(f"{OUT}/r97_{TGT if TGT == 'reshow' else 'D' + str(D // 3600)}_va_seed{SEED}.npy", pp); say("saved")
