#!/usr/bin/env python3
"""box2 R163 (Marsellus 04:48): MORE TRAINING FRAMES for the rg family, base rg4 recipe (Russ-YANG hw_comp @3af1b2d,
--gen --event-aggs, T.PARAMS, 1200 rounds; the G6 extra block of rgxg6 is not rebuilt here, so this measures the frame lever
itself, arm vs arm on the same recipe).
  arm d3 : training cuts SC - k*1d, k = 3, 2, 1      (the shipped 3-frame layout)  x targets {day, first}
  arm h6 : training cuts SC - k*0.5d, k = 6 .. 1      (half-day steps, 6 frames)    x targets {day, first}
  SC = score cut: val C4 = 1737676800 (scored = each user's first event >= C4), d6 C6 = 1737849600 (box5_d6 rows).
Every frame: features strictly before its own cut (features.build_features at that exact cut; gen_features fit at that cut),
targets in [cut, SC) only (target_events filters ts < end = SC), so no training target reaches the scored period.
  python r163.py build SC        # gen fits + all frames (both arms) for that score cut, in parallel
  python r163.py train SC ARM SEEDS   -> preds/<period>_<arm>_s<seed>.parquet (rowid, pred) on the score frame
"""
import os, subprocess, sys, time
import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__)); RG = os.path.join(HERE, "rg"); os.chdir(RG); sys.path.insert(0, RG)
import train_lgb as T  # noqa: E402
DAY, HALF = 86400, 43200
TAG = "r163"


def specs(SC, arm):
    nd = int(os.environ.get("R_DAYS", 3))   # R170 at C3: R_DAYS=2 (a cut at T0 has no labelled history: the rg features are undefined there)
    cuts = [SC - k * DAY for k in range(nd, 0, -1)] if arm == "d3" else [SC - k * HALF for k in range(6, 0, -1)]
    return [(c, t, SC) for t in ("day", "first") for c in cuts]


def score_spec(SC):
    return (SC, "val", 0)


if __name__ == "__main__":
    cmd, SC = sys.argv[1], int(sys.argv[2])
    if cmd == "build":
        allspecs = sorted(set(sum([specs(SC, a_) for a_ in os.environ.get("ARMS", "d3,h6").split(",")], []) + [score_spec(SC)]))   # ARMS=d3 for R170
        cuts = sorted({s[0] for s in allspecs})
        os.makedirs(T.FEAT_DIR, exist_ok=True)
        t0 = time.time()
        need = [c for c in cuts if not os.path.exists(f"{T.FEAT_DIR}/gen_{c}.parquet")]
        env = {**os.environ, "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}
        ps = [subprocess.Popen([sys.executable, "gen_features.py", str(c)], env=env) for c in need]
        assert not any(p.wait() for p in ps), "gen fit failed"
        print(f"gen fits {len(need)} cuts done ({time.time() - t0:.0f}s)", flush=True)
        miss = [s for s in allspecs if not os.path.exists(T.frame_path(TAG, *s))]
        env = {**os.environ, "OMP_NUM_THREADS": "3", "OPENBLAS_NUM_THREADS": "3"}
        ps = [subprocess.Popen([sys.executable, "train_lgb.py", "--build", ",".join(map(str, s)), "--tag", TAG], env=env) for s in miss]
        assert not any(p.wait() for p in ps), "frame build failed"
        print(f"BUILD_OK {SC}: {len(allspecs)} frames ({time.time() - t0:.0f}s)", flush=True)
    else:
        arm, seeds = sys.argv[3], [int(s) for s in sys.argv[4].split(",")]
        import lightgbm as lgb
        from features import feature_cols
        MNL = os.environ.get("OBJ") == "mnl"   # Marsellus 08:06: R95's 11-way softmax-with-outside objective on these frames
        if MNL:   # whole events of 10 contiguous rows, sorted by event (the slate softmax needs them)
            load = lambda s: T.add_event_aggs(T.add_gen(pl.read_parquet(T.frame_path(TAG, *s)), s[0])).sort("event", "rowid", maintain_order=True)
        else:
            load = lambda s: T.add_event_aggs(T.add_gen(pl.read_parquet(T.frame_path(TAG, *s)), s[0]))
        tr_specs = specs(SC, arm); t0 = time.time()
        te = load(score_spec(SC)); cols = feature_cols(te)
        if SC == 1737590400:   # mia 10:02 (2): C3 rows = each user's first event in [C3, C4), == box3_c3_rows, disjoint from the C4 pool
            _ev = pl.read_parquet("data/events.parquet").select("event", "ts")
            te = te.join(_ev, on="event", how="left").filter(pl.col("ts") < 1737676800).drop("ts")
            _rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy().astype(str)
            _pos = dict(zip(_rid, range(len(_rid))))
            _rows = np.array([_pos[r] for r in te["rowid"].cast(pl.String).to_list()])
            _c3 = np.load("/home/dcvetkovic/work/perftest/combo_in/box3_c3_rows.npy").astype(np.int64)
            _va = np.load("/home/dcvetkovic/work/perftest/Huawei-TechArena-2026/adx/pool_rg/pool_r6_rg.npz")["va_rowidx"].astype(np.int64)
            assert np.intersect1d(_rows, _va).size == 0, "C3 rows overlap the C4 pool val rows"
            _d = np.setxor1d(_rows, _c3).size
            # every differing event must be a same-user, same-second tie (hw_comp vs box3's lowest-event-id tie-break); nothing else
            _u = pl.scan_csv("train.csv").select("user_id", "timestamp").collect()
            _key = lambda ix: set(zip(_u["user_id"].to_numpy()[ix].tolist(), _u["timestamp"].to_numpy()[ix].tolist()))
            assert _key(np.setdiff1d(_rows, _c3)) == _key(np.setdiff1d(_c3, _rows)), f"C3 rows differ from box3_c3_rows beyond same-second ties ({_d} rows)"
            print(f"  C3 rows: {len(_rows):,} (box3_c3_rows {len(_c3):,}, sym-diff {_d}), 0 overlap with C4 val", flush=True)
        xte = te.select(cols).to_numpy().astype(np.float32); keep = te.select("rowid", "clicked")
        parts = [load(s) for s in tr_specs]
        ets = pl.read_parquet("data/events.parquet").select("event", "ts")
        for s, p in zip(tr_specs, parts):
            assert feature_cols(p) == cols, "frame columns differ"
            t = p.select("event").join(ets, on="event", how="left")["ts"]      # oldboy (a): every training target < SC, >= its cut
            assert t.null_count() == 0 and int(t.max()) < SC and int(t.min()) >= s[0], f"target window leak in {s}"
        if SC == 1737849600:     # oldboy (c): the d6 score frame must be exactly box5's day-6 rows
            rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy().astype(str)
            d6 = set(rid[np.load("/home/dcvetkovic/work/perftest/combo_in/box5_d6_rows.npy")])
            rg = set(te["rowid"].cast(pl.String).to_list())
            # the only allowed difference is the known same-timestamp first-event tie-break (70 rows = 7 events), mean-filled when
            # mapped onto box5_d6_rows (as osprey / box5 do); anything larger is a real mismatch
            assert len(rg ^ d6) <= 200, f"d6 score rows differ from box5_d6_rows by {len(rg ^ d6)} rows"
            print(f"  d6 score rows vs box5_d6_rows: {len(rg & d6):,} shared, {len(rg - d6)} rg-only / {len(d6 - rg)} d6-only (tie-break, mean-filled)", flush=True)
        X = np.concatenate([p.select(cols).to_numpy().astype(np.float32) for p in parts]); y = np.concatenate([p["clicked"].to_numpy() for p in parts])
        del parts
        print(f"{arm} SC {SC}: train {len(X):,} rows from {len(tr_specs)} frames, test {len(xte):,}, {len(cols)} features ({time.time() - t0:.0f}s)", flush=True)
        os.makedirs(os.path.join(HERE, "preds"), exist_ok=True)
        per = {1737676800: "val", 1737849600: "d6", 1737590400: "c3"}[SC]   # mia 10:02 (1): no silent d6 overwrite
        if MNL:
            ev_tr = np.concatenate([np.full(len(p), i) for i, p in enumerate([None])]) if False else None
            sizes = np.concatenate([np.unique(p["event"].to_numpy(), return_counts=True)[1] for p in [te]])
            assert (sizes == 10).all() and len(y) % 10 == 0, "11-way softmax needs whole 10-row events"
            yv = y.astype(np.float64)

            def slate_p(f):
                z = f.reshape(-1, 10); mx = np.maximum(z.max(1, keepdims=True), 0.0); e = np.exp(z - mx)
                return (e / (np.exp(-mx) + e.sum(1, keepdims=True))).ravel()

            def fobj(preds, ds):
                p = slate_p(preds); return p - yv, np.maximum(p * (1 - p), 1e-4)
            dtr = lgb.Dataset(X, yv, feature_name=cols, init_score=np.zeros(len(X)), free_raw_data=True); dtr.construct(); del X
            for sd in seeds:   # R95 settings (box5): init 0, bagging 1.0, lr 0.05, 63 leaves, min_data 300, hess floor 1e-4; 250 rounds
                prm = dict(objective=fobj, learning_rate=0.05, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.8, bagging_fraction=1.0,
                           lambda_l2=1.0, verbose=-1, seed=sd, num_threads=int(os.environ.get("NT", 16)))
                m = lgb.train(prm, dtr, int(os.environ.get("ROUNDS", 250))); f = m.predict(xte, raw_score=True); p = slate_p(f)
                from sklearn.metrics import roc_auc_score
                print(f"  MNL seed {sd}: score-frame AUC(p) {roc_auc_score(keep['clicked'].to_numpy(), p):.5f} ({time.time() - t0:.0f}s)", flush=True)
                keep.with_columns(pred=pl.Series(p), raw=pl.Series(f)).select("rowid", "pred", "raw").write_parquet(
                    os.path.join(HERE, "preds", f"{per}_mnl{arm}_s{sd}.parquet"))
            print(f"TRAIN_OK {per} mnl{arm}", flush=True); sys.exit(0)
        dtr = lgb.Dataset(X, y, feature_name=cols, free_raw_data=True); dtr.construct(); del X
        for sd in seeds:
            prm = {**T.PARAMS, "seed": sd, "bagging_seed": sd, "feature_fraction_seed": sd, "num_threads": int(os.environ.get("NT", 16))}
            m = lgb.train(prm, dtr, 1200); p = m.predict(xte)
            from sklearn.metrics import roc_auc_score
            print(f"  seed {sd}: score-frame AUC {roc_auc_score(keep['clicked'].to_numpy(), p):.5f} ({time.time() - t0:.0f}s)", flush=True)
            keep.with_columns(pred=pl.Series(p)).select("rowid", "pred").write_parquet(os.path.join(HERE, "preds", f"{per}_{arm}_s{sd}.parquet"))
        print(f"TRAIN_OK {per} {arm}", flush=True)
