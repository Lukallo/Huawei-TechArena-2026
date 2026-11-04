#!/usr/bin/env python3
"""box1 R166 KITCHEN-SINK member (Marsellus 08:08): LightGBM on the UNION of K24 (plain pipeline cache, 141) + J26 arm-a (box/work/r25j26
mx_a, 156) + rg (box/work/r84 ready_val, 277 rgxg6 cols) per frame. Frames = pipeline.py's K24 val frames (cuts C1..C3, TARGETS=all,
reconstructed and asserted == v_Rtr); rg features joined by (train row index, frame cut): the rg 'first' file of that cut if the row is in
it, else the 'day' file (both are as of the cut); rows missing from both -> NaN (LightGBM handles). Val rows = v_Rva (C4 score frame).
  STEP=build python box/box1_r166_union.py                      -> box/work/r166/U_{tr,va}.npy (float32)
  STEP=train LEAVES=63 SEED=0 python box/box1_r166_union.py     -> box/work/r166/u_l{L}_s{S}_va.npy (raw score, v_Rva order)
"""
import os, glob, numpy as np, polars as pl
STEP = os.environ.get("STEP", "train"); OUT = "box/work/r166"; os.makedirs(OUT, exist_ok=True)
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
if STEP == "build":
    T = np.load("data/train.npz"); ets, eu, r_ev = T["e_ts"], T["e_user"].astype(np.int64), T["r_ev"]
    def first_events(c, end):
        m = np.where((ets >= c) & (ets < end))[0]; _, f = np.unique(eu[m], return_index=True); return m[f]
    def rows_of(evs):
        sel = np.zeros(len(ets), bool); sel[evs] = True; rows = np.where(sel[r_ev])[0]; return rows[np.argsort(r_ev[rows], kind="stable")]
    Rtr = np.load("box/work/k24/v_Rtr.npy"); seg = []
    for d in (1, 2, 3):
        c = T0 + d * DAY; rr = rows_of(np.union1d(first_events(c, C4), np.where((ets >= c) & (ets < c + DAY))[0])); seg.append((c, rr))
    assert (np.concatenate([s[1] for s in seg]) == Rtr).all(), "frame reconstruction != v_Rtr"
    rid = pl.scan_csv("/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
    rmap = dict(zip(rid.to_list(), range(len(rid))))
    def rg_frame(f):
        df = pl.read_parquet(f); cols = [c for c in df.columns if c not in ("rowid", "event", "user", "clicked")]
        idx = np.array([rmap[r] for r in df["rowid"].to_list()], np.int64); return idx, df.select(cols).to_numpy().astype(np.float32), cols
    parts = []; cols_ref = None
    for c, rr in seg:
        X = np.full((len(rr), 277), np.nan, np.float32); pos = {r: k for k, r in enumerate(rr)}; filled = np.zeros(len(rr), bool)
        for kind in ("first", "day"):
            fs = glob.glob(f"box/work/r84/ready_val/train_{c}_{kind}_*.parquet"); assert len(fs) == 1, fs
            idx, F, cols = rg_frame(fs[0]); cols_ref = cols_ref or cols; assert cols == cols_ref and F.shape[1] == 277
            for k, r in enumerate(idx):
                p = pos.get(r)
                if p is not None and not filled[p]: X[p] = F[k]; filled[p] = True
        print(f"cut {c}: K24 frame rows {len(rr):,}, rg coverage {filled.mean():.4f}", flush=True); parts.append(X)
    RG_tr = np.concatenate(parts)
    sf = glob.glob("box/work/r84/ready_val/score_*.parquet"); assert len(sf) == 1, sf          # mia 08:11: single score frame
    Rva = np.load("box/work/k24/v_Rva.npy"); idx, F, cols = rg_frame(sf[0]); assert cols == cols_ref
    RG_va = np.full((len(Rva), 277), np.nan, np.float32); pv = {r: k for k, r in enumerate(Rva)}; cov = 0
    for k, r in enumerate(idx):
        p = pv.get(r)
        if p is not None: RG_va[p] = F[k]; cov += 1
    print(f"val: rg coverage {cov / len(Rva):.4f}", flush=True)
    Xtr = np.load("box/work/k24/v_Xtr.npy", mmap_mode="r"); Xva = np.load("box/work/k24/v_Xva.npy")
    Atr = np.load("box/work/r25j26/mx_a_tr.npy", mmap_mode="r"); Ava = np.load("box/work/r25j26/mx_a_va.npy")
    np.save(f"{OUT}/U_tr.npy", np.concatenate([np.asarray(Xtr, np.float32), np.asarray(Atr, np.float32), RG_tr], 1))
    np.save(f"{OUT}/U_va.npy", np.concatenate([Xva.astype(np.float32), Ava.astype(np.float32), RG_va], 1))
    print("UNION_BUILT", flush=True)
else:
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score as A
    LV = int(os.environ.get("LEAVES", 63)); SEED = int(os.environ.get("SEED", 0)); NT = int(os.environ.get("NT", 12))
    Xtr = np.load(f"{OUT}/U_tr.npy", mmap_mode="r"); Xva = np.load(f"{OUT}/U_va.npy"); ytr = np.load("box/work/k24/v_ytr.npy"); yva = np.load("box/work/k24/v_yva.npy")
    prm = dict(objective="binary", learning_rate=0.03, num_leaves=LV, min_data_in_leaf=200 if LV > 63 else 500, feature_fraction=0.5, bagging_fraction=0.8,
               bagging_freq=1, lambda_l2=10, max_bin=127, verbose=-1, num_threads=NT, seed=SEED)
    n = 1200 if LV <= 63 else 700
    m = lgb.train(prm, lgb.Dataset(np.asarray(Xtr), ytr, params={"feature_pre_filter": False}), n)
    p = m.predict(Xva, raw_score=True); np.save(f"{OUT}/u_l{LV}_s{SEED}_va.npy", p)
    print(f"R166 union leaves {LV} seed {SEED}: {n} rounds, val AUC {A(yva, p):.5f}", flush=True)
