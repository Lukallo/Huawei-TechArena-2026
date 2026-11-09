#!/usr/bin/env python3
"""box2 J25/J27: box1's rg columns (box1_rgcols_{mode}_c<d>.npz: rowid, X [n,16], names; built strictly before c_d) joined onto the
K24 cache rows, merged with an existing EXPO_EXTRA npz (e.g. expoBg6_{mode}.npz) -> one EXPO_EXTRA file for mg_head.py.

  MODE=val|final CACHE=<K24 cache dir> MERGE=<expoBg6_mode.npz> RG=<dir with box1_rgcols_*> OUT=<out.npz> python box/box2_rgextra.py

Training block d (rows whose own cutoff is c_d, recovered as box/family.py does) takes file c_d; the test block takes c4 (val) / c7 (final).
Train row index -> rowid via train.csv's rowid column (row position = train row index, as r7_box_map.py); eval via eval.npz r_rowid.
Rows rg does not cover are filled with the block's column median (logged; the MNL head needs finite inputs); a `rg_miss` flag is added.
"""
import os
import pickle
import time
import zipfile

import numpy as np
from numpy.lib import format as npformat
import pandas as pd
import polars as pl

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
DAY, T0 = 86400, 1737331200
MODE = os.environ["MODE"]; CACHE = os.environ["CACHE"]; MERGE = os.environ["MERGE"]; RG = os.environ["RG"]; OUT = os.environ["OUT"]
PRE = "v_" if MODE == "val" else "final_"; NTR = 3 if MODE == "val" else 6; TEST = 4 if MODE == "val" else 7
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
r_ts = T["e_ts"][T["r_ev"]]
Rtr = np.load(f"{CACHE}/{PRE}Rtr.npy").astype(np.int64)
Rte = np.load(f"{CACHE}/{PRE}Rva.npy" if MODE == "val" else f"{CACHE}/final_Rev.npy").astype(np.int64)
ets = r_ts[Rtr]; blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR + 1)) and (ets >= T0 + blk * DAY).all(), "cache blocks"
tr_rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy().astype(str)
assert len(tr_rid) == len(T["r_ev"]), "train.csv rows != train.npz rows"
say(f"{MODE}: train rows {len(Rtr):,} blocks {[(d, int((blk == d).sum())) for d in range(1, NTR + 1)]}, test {len(Rte):,}")
names = None


class _SafeUnpickler(pickle.Unpickler):
    """box1's rowid member is an object array (np.save pickles it). Only numpy's array-reconstruction callables are allowed,
    so a file from another machine cannot run code on load."""
    OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
          ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) in self.OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def safe_rowid(path):
    with zipfile.ZipFile(path) as zf, zf.open("rowid.npy") as f:
        v = npformat.read_magic(f)
        shape, _, dt = npformat.read_array_header_1_0(f) if v == (1, 0) else npformat.read_array_header_2_0(f)
        if dt != np.dtype("O"):
            return np.load(path, allow_pickle=False)["rowid"].astype(str)
        a = _SafeUnpickler(f).load()
    a = np.asarray(a)
    assert a.shape == shape and all(isinstance(x, str) for x in a[:1000]), f"{path}: rowid is not an array of str"
    return a.astype(str)


def block(d, rids):
    global names
    p = f"{RG}/box1_rgcols_{MODE}_c{d}.npz"
    z = np.load(p, allow_pickle=False)
    nm = [str(x) for x in z["names"]]; names = names or nm; assert nm == names, f"c{d} names differ"
    X = pd.DataFrame(z["X"].astype(np.float32), index=pd.Index(safe_rowid(p)))
    assert X.index.is_unique, f"c{d} duplicate rowids"
    out = X.reindex(rids).to_numpy(np.float32); miss = np.isnan(out).all(1)
    med = np.nanmedian(out, 0); out = np.where(np.isnan(out), med, out).astype(np.float32)
    say(f"  c{d}: {len(rids):,} rows, rg file {len(X):,} rows, missing {int(miss.sum()):,} ({miss.mean():.4%}) -> median fill")
    return np.column_stack([out, miss.astype(np.float32)])


Ftr = np.zeros((len(Rtr), 17), np.float32)
for d in range(1, NTR + 1):
    m = np.flatnonzero(blk == d); Ftr[m] = block(d, tr_rid[Rtr[m]])
te_rid = tr_rid[Rte] if MODE == "val" else E["r_rowid"][Rte].astype(str)
Ate = block(TEST, te_rid)
NAMES = ["rg_" + n for n in names] + ["rg_miss"]
zb = np.load(MERGE)
assert str(zb["mode"]) == MODE and np.array_equal(zb["Rtr"], Rtr) and np.array_equal(zb["Rte"], Rte), "MERGE rows differ from the cache"
Ftr = np.hstack([zb["Ftr"].astype(np.float32), Ftr]); Ate = np.hstack([zb["Ate"].astype(np.float32), Ate])
NAMES = [str(x) for x in zb["names"]] + NAMES
assert np.isfinite(Ftr).all() and np.isfinite(Ate).all() and len(set(NAMES)) == len(NAMES)
tmp = OUT + ".tmp.npz"
np.savez(tmp, Ftr=Ftr, Ate=Ate, names=np.array(NAMES), Rtr=Rtr, Rte=Rte, mode=MODE); os.replace(tmp, OUT)
say(f"RGX_OK wrote {OUT}: {len(NAMES)} columns (merged {len(zb['names'])} + rg 17)")
