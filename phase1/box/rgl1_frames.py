#!/usr/bin/env python3
"""QUEUE J12: magpie's L14 b0 signed-ALS columns (the kept l15_l14xm's arm) for every Russ-YANG rg4 frame, fitted at the
frame's own cutoff. Modelled on Adarsh's r7_expo_frames.py (same frame specs). Writes
<FEAT>/rgl1_<cutoff>_<target>_<end>.parquet (rowid + l14_* float32), the --extra input of r7_rg_lgbx.py.

  python box/rgl1_frames.py val|submit CUTOFF        (one process per cutoff: both frames of that cutoff share one fit)
  python box/rgl1_frames.py merge val|submit         (rgxl1_* = rgx_* joined with rgl1_* on rowid)

Run from the box repo root (data/{train,eval}.npz). The lineage code is magpie's, read from MG_DIR (default ../jobs/m22 =
JOB-magpie-22's worktree: mg_head.py + mg_l9_adapters.py + mg_l14_sph.py + mg_l1_sals.py), used exactly as its STEP=cols:
mg_head.py's module body up to the STEP=head section is executed as a library (adapters + append_eval), then
L14.columns(cut, events) = mg_l14_sph fit at `cut` (slates with e_ts < cut, history h_ts < cut, HCUT=1) + its event
features for the requested events. Config = mg_l14_b0 / l15_l14xm: K=24 SPH=8 end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1
LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean.
Leak: every scored event has e_ts >= cut (asserted; the eval frame's events are >= 27 Jan, appended with dummy labels that
no fit reads); the adapter's fit reads only data before cut (LEAKTEST'd in JOB-magpie-22's smoke). LEAKTEST=1 here reruns
that check on this frame's events.
"""
import os
import sys
import time
import types

B14 = dict(MG_ADAPTERS="mg_l9_adapters", K="24", SPH="8", SPH_MODE="end", W0="0", ANC="0.3", WSNC="0.1", INIT="svd",
           WS="0.1", LAM="3", SW="20", A="0.3", BIAS="0", IVAR="1", SKAGG="mean")
FEAT = os.environ.get("FEAT", "../jobs/j8/data/rg/repo/data/feat")
TRAIN_CSV = os.environ.get("TRAIN_CSV", "../jobs/j8/data/rg/repo/train.csv")
DAY = 86400

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402


def specs(mode):
    score = 1737676800 if mode == "val" else 1737936000
    return [(score - k * DAY, t, score) for t in ("day", "first") for k in (3, 2, 1)] + \
           [(score, "val" if mode == "val" else "eval", 0)]


def merge(mode):
    for c, t, e in specs(mode):
        a = pl.read_parquet(f"{FEAT}/rgx_{c}_{t}_{e}.parquet"); b = pl.read_parquet(f"{FEAT}/rgl1_{c}_{t}_{e}.parquet")
        m = a.join(b, on="rowid", how="inner")
        assert len(m) == len(a) == len(b), (c, t, len(a), len(b), len(m))
        m.write_parquet(f"{FEAT}/rgxl1_{c}_{t}_{e}.parquet"); print(f"rgxl1_{c}_{t}_{e}: {m.shape}", flush=True)


def main(mode, cut):
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
    for k, v in B14.items():
        os.environ[k] = v
    os.environ.update(STEP="cols", HMODE="val" if mode == "val" else "final", CACHE="box/work/k24", LIN="l14", HCUT="1")
    mg = os.path.abspath(os.environ.get("MG_DIR", "../jobs/m22"))
    sys.path.insert(0, mg)
    src = open(f"{mg}/mg_head.py").read()
    src = src[:src.index("# ====================================================================== STEP=head")]
    H = types.ModuleType("mg_head"); H.__file__ = f"{mg}/mg_head.py"; sys.modules["mg_head"] = H
    exec(compile(src, H.__file__, "exec"), H.__dict__)
    A = H.ADAPTERS["l14"](mode != "val"); M = A.mod; nEt, nRt = A.nEt, A.nRt
    log(f"L14 adapter cfg {A.cfg()}; train events {nEt:,}, rows {nRt:,}; total rows {len(M.r_ev):,}")
    rid = (pl.scan_csv(TRAIN_CSV, schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"])
    assert len(rid) == nRt
    pos_tr = pl.DataFrame({"rowid": rid, "r": np.arange(nRt)})
    E = np.load("data/eval.npz")
    pos_ev = pl.DataFrame({"rowid": E["r_rowid"].astype(str), "r": np.arange(len(E["r_rowid"])) + nRt})
    todo = [(c, t, e) for c, t, e in specs(mode) if c == cut and not os.path.exists(f"{FEAT}/rgl1_{c}_{t}_{e}.parquet")]
    if not todo:
        log("nothing to do"); return
    frames, gall = [], []
    for c, t, e in todo:
        fr = pl.read_parquet(f"{FEAT}/rg4_{c}_{t}_{e}.parquet", columns=["rowid"])
        m = fr.join(pos_ev if t == "eval" else pos_tr, on="rowid", how="left")
        assert m["r"].null_count() == 0 and len(m) == len(fr), f"{t}: unmapped rowids"
        g = m["r"].to_numpy().astype(np.int64)
        assert (g >= nRt).all() if t == "eval" else (g < nRt).all()
        frames.append((c, t, e, fr["rowid"], g)); gall.append(g)
    g = np.unique(np.concatenate(gall)); evs = np.unique(M.r_ev[g])
    assert np.array_equal(np.sort(M.ev_rows[evs].ravel()), g), "frame rows are not whole 10-row events"
    assert (M.e_ts[evs] >= cut).all(), "a scored event lies before the cutoff"
    log(f"cutoff {cut}: frames {[t for _, t, _, _, _ in frames]}, {len(evs):,} events / {len(g):,} rows")
    X, names, rows = A.columns(cut, evs)
    rows = np.asarray(rows, np.int64)
    if int(os.environ.get("LEAKTEST", 0)):
        H.leak_test(A, cut, evs, X, names, rows)
    kc = [j for j, n in enumerate(names) if n not in A.drop]; nm = [A.prefix + names[j] for j in kc]
    o = np.argsort(rows)
    for c, t, e, rowid, gg in frames:
        p = np.minimum(np.searchsorted(rows[o], gg), len(rows) - 1)
        assert (rows[o][p] == gg).all(), "row join failed"
        Xs = np.ascontiguousarray(X[o[p]][:, kc], dtype=np.float32)
        out = pl.DataFrame({"rowid": rowid, **{n: Xs[:, j] for j, n in enumerate(nm)}})
        if t != "eval":
            from sklearn.metrics import roc_auc_score
            y = M.r_click[gg]; j = nm.index("l14_cosf")
            log(f"  {t}: sanity AUC l14_cosf {roc_auc_score(y, np.nan_to_num(Xs[:, j])):.4f}")
        path = f"{FEAT}/rgl1_{c}_{t}_{e}.parquet"
        out.write_parquet(path + ".tmp"); os.replace(path + ".tmp", path)
        log(f"  wrote {path}: {len(out):,} rows x {len(nm)} cols, non-finite {int((~np.isfinite(Xs)).sum())}")


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2])
    else:
        main(sys.argv[1], int(sys.argv[2]))
