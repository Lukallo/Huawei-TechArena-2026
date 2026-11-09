#!/usr/bin/env python3
"""box1 R83: R25 taste columns for every Russ-YANG rg4 frame, at that frame's OWN cutoff c, keyed by rowid; merged with rgxg6_ into
rgxg6r25_ (the --extra of r7_rg_lgbx.py). Mirrors rgrare_frames.py (J45). Item vectors = box1's R25 _r25gb1 at c (box/work/r25).
User U_c = unit mean of R25 vectors over the user's deduped clicks < c (history h_ts < c + slate clicks e_ts < c); skip centroid S_c
over the user's skipped slate items < c. Cols: r25_cos = U.v, r25_roc = (U - 0.8 n_s/(n_s+50) S).v, r25_hist = (mean v over the
scored event's own history items with h_ts < c).v, each + within-event rank and gap to the event max; r25_n = log1p(#clicks < c).
  python box/rgr25_frames.py <cutoff>       (repo root)
"""
import os, sys, time
import numpy as np, pandas as pd, polars as pl
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
NU, NI = 54456, 50000
c = int(sys.argv[1]); F = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/data/feat"
TRAIN_CSV = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv"
frames = [(t, e) for e in (1737676800, 1737936000) for t in ("day", "first") if c < e and os.path.exists(f"{F}/rg4_{c}_{t}_{e}.parquet")]
frames += [(t, 0) for t in ("val", "eval") if os.path.exists(f"{F}/rg4_{c}_{t}_0.parquet")]
todo = [(t, e) for t, e in frames if not os.path.exists(f"{F}/rgxg6r25_{c}_{t}_{e}.parquet") and os.path.exists(f"{F}/rgxg6_{c}_{t}_{e}.parquet")]
if not todo:
    say(f"cutoff {c}: nothing to do"); sys.exit(0)
Tz = np.load("data/train.npz"); Ez = np.load("data/eval.npz")
TB = {k: Tz[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
EB = {k: Ez[k] for k in ("r_ev", "r_user", "r_item", "e_user", "e_ts", "h_off", "h_item", "h_ts", "r_rowid")}
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
V = unit(np.load(f"box/work/r25/sphfit_c{c}_k24_r25gb1.npy").astype(np.float64))
pre = (TB["e_ts"] < c)[TB["r_ev"]]; ck = pre & (TB["r_click"] == 1); sk = pre & (TB["r_click"] == 0)
hu = np.r_[np.repeat(TB["e_user"], np.diff(TB["h_off"])), np.repeat(EB["e_user"], np.diff(EB["h_off"]))]
hi = np.r_[TB["h_item"], EB["h_item"]]; ht = np.r_[TB["h_ts"], EB["h_ts"]]; hk = ht < c
cl = pd.DataFrame({"u": np.r_[hu[hk], TB["r_user"][ck]], "i": np.r_[hi[hk], TB["r_item"][ck]]}).drop_duplicates()
cu, ci = cl.u.values.astype(np.int64), cl.i.values.astype(np.int64)
Us = np.zeros((NU, V.shape[1])); np.add.at(Us, cu, V[ci]); n_c = np.bincount(cu, minlength=NU).astype(float); U = unit(Us)
su, si = TB["r_user"][sk].astype(np.int64), TB["r_item"][sk].astype(np.int64)
Ss = np.zeros((NU, V.shape[1])); np.add.at(Ss, su, V[si]); n_s = np.bincount(su, minlength=NU).astype(float); S = unit(Ss)
Ur = U - 0.8 * (n_s / (n_s + 50))[:, None] * S
say(f"cutoff {c}: click cells {len(cl):,}, skips {len(su):,}")
rid_tr = pl.scan_csv(TRAIN_CSV, schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
pos_tr = pl.DataFrame({"rowid": rid_tr, "r": np.arange(len(rid_tr))})
pos_ev = pl.DataFrame({"rowid": EB["r_rowid"].astype(str), "r": np.arange(len(EB["r_rowid"]))})
for t, e in todo:
    tb = EB if t == "eval" else TB
    fr = pl.read_parquet(f"{F}/rg4_{c}_{t}_{e}.parquet", columns=["rowid"]).join(pos_ev if t == "eval" else pos_tr, on="rowid", how="left")
    assert fr["r"].null_count() == 0; R = fr["r"].to_numpy().astype(np.int64)
    ev = tb["r_ev"][R].astype(np.int64); u = tb["r_user"][R].astype(np.int64); i = tb["r_item"][R].astype(np.int64)
    assert (tb["e_ts"][ev] >= c).all(), "scored rows before the cutoff"
    ue, rp = np.unique(ev, return_inverse=True); ho = tb["h_off"]
    cnt = ho[ue + 1] - ho[ue]; hidx = np.repeat(ho[ue], cnt) + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    keep = tb["h_ts"][hidx] < c; hev = np.repeat(np.arange(len(ue)), cnt)[keep]; hit = tb["h_item"][hidx][keep].astype(np.int64)
    Hs = np.zeros((len(ue), V.shape[1])); np.add.at(Hs, hev, V[hit]); nh = np.bincount(hev, minlength=len(ue)); Hm = unit(Hs)
    a = (U[u] * V[i]).sum(1); b = (Ur[u] * V[i]).sum(1); h = np.where(nh[rp] > 0, (Hm[rp] * V[i]).sum(1), 0.0)
    D = pd.DataFrame({"e": ev, "a": a, "b": b, "h": h}); g = D.groupby("e")
    cols = {"r25_cos": a, "r25_roc": b, "r25_hist": h, "r25_n": np.log1p(n_c[u])}
    for k in ("a", "b", "h"):
        nm = {"a": "r25_cos", "b": "r25_roc", "h": "r25_hist"}[k]
        cols[nm + "_rk"] = g[k].rank(pct=True).values; cols[nm + "_dev"] = D[k].values - g[k].transform("max").values
    df = pl.DataFrame({"rowid": fr["rowid"], **{k: np.asarray(v, np.float32) for k, v in cols.items()}})
    x = pl.read_parquet(f"{F}/rgxg6_{c}_{t}_{e}.parquet"); n0 = len(x)
    m = x.join(df, on="rowid", how="left"); assert len(m) == n0 and m["r25_cos"].null_count() == 0
    m.write_parquet(f"{F}/rgxg6r25_{c}_{t}_{e}.parquet")
    say(f"cutoff {c} {t}_{e}: {n0:,} rows -> rgxg6r25 (no-click users {(n_c[u] == 0).mean():.4f})")
