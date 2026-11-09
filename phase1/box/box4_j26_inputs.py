#!/usr/bin/env python3
"""box4 J26: MNL exposure-branch inputs = expo_{mode}.npz (Q11+Q23, raw) + G6 extras + L14 b0 per-day columns [+ L28 expoB].
Same layout as box/box3_mnlx_inputs.py (float32 .npy, rows = the lineage cache rows {v_|final_}Rtr / v_Rva | final_Rev); the
net's prep() does the scaling. L14 per-day files (mg_head.py STEP=cols LIN=l14, data_l15-style dir) are joined onto the cache
rows exactly as mg_head.join_lineage does: training block d (blocks = points where the row event time drops) from the day-d file,
the test rows from the C4 (val) / C7 (final) file; every row must be present (asserted). NaNs are counted, then set to 0.
  MODE=val|final DIR=box/work/k24 G6X=<g6x npz> L14=<dir with mg_head_l14_{mode}_c<d>.npz> [EXPOB=<expoB_{mode}.npz>] OUT=<prefix>
"""
import os
import numpy as np

MODE, DIR, OUT = os.environ["MODE"], os.environ["DIR"], os.environ["OUT"]
G6X, L14, EXPOB = os.environ["G6X"], os.environ["L14"], os.environ.get("EXPOB", "")
T0, DAY = 1737331200, 86400
NTR, TEST_DAY = (3, 4) if MODE == "val" else (6, 7)
pre = "v_" if MODE == "val" else "final_"
Rtr = np.load(f"{DIR}/{pre}Rtr.npy").astype(np.int64); Rte = np.load(f"{DIR}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy").astype(np.int64)
T = np.load("data/train.npz"); ets = T["e_ts"][T["r_ev"]][Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR + 1)) and (starts % 10 == 0).all(), "cache blocks"
parts_tr, parts_te, names = [], [], []

z = np.load(f"{DIR}/expo_{MODE}.npz"); assert len(z["Ftr"]) == len(Rtr) and len(z["Ate"]) == len(Rte), "expo rows"
parts_tr.append(z["Ftr"]); parts_te.append(z["Ate"]); names += [f"expo_{n}" for n in z["names"]] if "names" in z.files else []
g = np.load(G6X); assert str(g["mode"]) == MODE and np.array_equal(g["Rtr"], Rtr) and np.array_equal(g["Rte"], Rte), "G6X rows"
parts_tr.append(g["Ftr"]); parts_te.append(g["Ate"]); names += [str(n) for n in g["names"]]


def one(day, keys):
    z = np.load(f"{L14}/mg_head_l14_{MODE}_c{day}.npz")
    assert int(z["cut"]) == T0 + day * DAY and str(z["mode"]) == MODE and str(z["lin"]) == "l14" and not int(z["smoke"]), day
    r = z["rows"].astype(np.int64); o = np.argsort(r); p = np.minimum(np.searchsorted(r[o], keys), len(r) - 1)
    assert (r[o][p] == keys).all() and len(r) == len(keys), f"L14 day {day}: incomplete join"
    return np.asarray(z["X"])[o[p]], [str(x) for x in z["names"]], str(z["cfg"])


Ltr = None; cfgs = set()
for d in range(1, NTR + 1):
    m = np.flatnonzero(blk == d); X, nm, cf = one(d, Rtr[m]); cfgs.add(cf)
    if Ltr is None:
        Ltr = np.zeros((len(Rtr), X.shape[1]), np.float32); lnames = nm
    assert nm == lnames; Ltr[m] = X
Lte, nm, cf = one(TEST_DAY, Rte); cfgs.add(cf); assert nm == lnames and len(cfgs) == 1, cfgs
parts_tr.append(Ltr); parts_te.append(Lte); names += lnames
if EXPOB:
    e = np.load(EXPOB); assert e["Ftr"].shape[0] == len(Rtr) and e["Ate"].shape[0] == len(Rte), "expoB rows"
    parts_tr.append(e["Ftr"]); parts_te.append(e["Ate"]); names += [str(n) for n in e["names"]] if "names" in e.files else []
RG = os.environ.get("RG", "")   # J26c: dir with box1_rgcols_{mode}_c<d>.npz (rowid-keyed; object rowids read without pickle)
if RG:
    import sys
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from box4_safe_npz import load_npz
    trid = np.load(os.environ.get("TRAIN_ROWID", "box/work/box4_train_rowid.npy"))   # verified train.csv row order map
    teid = trid[Rte] if MODE == "val" else np.load("data/eval.npz")["r_rowid"][Rte]

    def rg(day, keys):
        # box1's rg frames pick the same events except a few same-minute 'first event' tie-breaks (<= 5 events per block, equal
        # frame sizes): those rows are filled with the block's column means (~0 after the net's standardisation), capped and logged
        z = load_npz(f"{RG}/box1_rgcols_{MODE}_c{day}.npz")
        ix = pd.Index(z["rowid"]).get_indexer(keys); miss = ix < 0
        cap = 5e-4 if day == TEST_DAY else 1e-4
        assert miss.mean() <= cap, f"rg day {day}: {int(miss.sum())} of {len(keys)} rows missing (cap {cap})"
        X = np.empty((len(keys), z["X"].shape[1]), np.float32); X[~miss] = z["X"][ix[~miss]]
        X[miss] = z["X"].mean(0)
        print(f"  rg {MODE} c{day}: {len(keys):,} rows, {int(miss.sum())} filled with column means ({miss.mean():.1e})", flush=True)
        return X, [f"rg_{n}" for n in z["names"]]
    Gtr = None
    for d in range(1, NTR + 1):
        m = np.flatnonzero(blk == d); X, gn = rg(d, trid[Rtr[m]])
        if Gtr is None:
            Gtr = np.zeros((len(Rtr), X.shape[1]), np.float32); gnames = gn
        assert gn == gnames; Gtr[m] = X
    Gte, gn = rg(TEST_DAY, teid); assert gn == gnames
    parts_tr.append(Gtr); parts_te.append(Gte); names += gnames
Ftr = np.hstack(parts_tr).astype(np.float32); Ate = np.hstack(parts_te).astype(np.float32)
ntr, nte = int((~np.isfinite(Ftr)).sum()), int((~np.isfinite(Ate)).sum())
Ftr[~np.isfinite(Ftr)] = 0; Ate[~np.isfinite(Ate)] = 0
a, b = ("tr", "va") if MODE == "val" else ("ftr", "fev")
np.save(f"{OUT}_{a}.npy", Ftr); np.save(f"{OUT}_{b}.npy", Ate)
print(f"J26_INPUTS_OK {MODE}: expo {z['Ftr'].shape[1]} + G6 {g['Ftr'].shape[1]} + L14 {len(lnames)}"
      + (f" + expoB {e['Ftr'].shape[1]}" if EXPOB else "") + (f" + rg {len(gnames)}" if RG else "") + f" = {Ftr.shape[1]} cols; train {Ftr.shape}, test {Ate.shape}; "
      f"non-finite set to 0: train {ntr:,}, test {nte:,}; L14 cfg {cfgs.pop()}", flush=True)
