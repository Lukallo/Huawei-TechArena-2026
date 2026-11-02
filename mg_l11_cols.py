"""loop-magpie L11 step 1: L1's signed-ALS columns for exactly the rows of the box's production caches.

One process per cutoff day. For each cutoff c_d = T0 + d days it fits L1's signed observed-only ALS (mg_l1_sals.fit,
imported unchanged, e_ts < c_d slates and h_ts < c_d history only) and scores, with that fit, exactly the cache rows
whose own cutoff is c_d (mg_l1_sals.event_features, HCUT=1):
  L11_MODE=val   DAY=1,2,3 -> the training block d of {CACHE}/{PRE}Rtr.npy        (pipeline.py VAL_DAY=4 cache)
                 DAY=4     -> every row of {CACHE}/{PRE}Rva.npy (train-row indices, day-4 first events)
  L11_MODE=final DAY=1..6  -> the training block d of {CACHE}/final_Rtr.npy        (pipeline.py final cache)
                 DAY=7     -> every row of {CACHE}/final_Rev.npy (eval.npz row indices)
Training blocks are recovered exactly as box/xfam.py and box/family.py do (Rtr is the concatenation of
pipeline.train_events(c) over the cutoffs in order; a new block starts where the row time decreases), and the block
contents are asserted: block count = cutoff count, every row of block d has c_d <= e_ts < end, whole events only.
Writes {OUT}/mg_l11_{L11_MODE}_c{DAY}.npz: rows (cache row keys in cache order: train-row index, or eval.npz row index
for DAY=7 final), X (float32, len(rows) x n), names (l1_*), cut, mode, day, cfg. mg_l11_family.py joins by row index.

env: L11_MODE, DAY, CACHE, PRE (val, default v_), OUT, POOL (pool npz, mg_l1_sals reads it at import);
     L1 config passes through to mg_l1_sals (K, A, LAM, WS, SW, INIT, BIAS; JOB-magpie-1: K=16 INIT=svd WS=0.1 LAM=3
     SW=20 A=0.3). SMOKE=1: SW=2 and only the first 2,000 events of the block (use a separate OUT; not joinable in
     full, mg_l11_family.py SMOKE=1 accepts the gaps).
Leak: the fit at c_d reads train impressions/labels with e_ts < c_d and history entries with h_ts < c_d (in final mode
the eval events are appended as in mg_l1_sals MODE=final; they all have e_ts >= 27 Jan > c_d, and their labels are dummy
zeros that no fit can read); every scored event has e_ts >= c_d (asserted); a scored row adds only its own slate and its
own history with h_ts < c_d (HCUT=1). Each cache row gets its columns from the fit at its own block's cutoff, the same
rule the production cache uses for its own columns.
"""
import os
import sys
import time

import numpy as np

L11_MODE = os.environ["L11_MODE"]; assert L11_MODE in ("val", "final")
DAYI = int(os.environ["DAY"]); CACHE = os.environ["CACHE"]; OUT = os.environ["OUT"]
PRE = os.environ.get("PRE", "v_") if L11_MODE == "val" else "final_"
SMOKE = int(os.environ.get("SMOKE", 0))
if SMOKE:
    os.environ["SW"] = os.environ.get("SMOKE_SW", "2")
os.environ["MODE"] = "lib"           # mg_l1_sals: load data + define fit/event_features, run none of its modes
os.environ["HCUT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mg_l1_sals as L  # noqa: E402

t0 = time.time()
log = lambda *a: print(*a, f"[{time.time() - t0:.0f}s]", flush=True)
DAY, T0 = 86400, 1737331200
C7 = T0 + 7 * DAY
assert L.C4 == T0 + 4 * DAY
cut = T0 + DAYI * DAY
NTR_DAYS = 3 if L11_MODE == "val" else 6
TEST_DAY = NTR_DAYS + 1
assert 1 <= DAYI <= TEST_DAY, f"DAY {DAYI} out of range for {L11_MODE}"
nEt, nRt = len(L.e_user), len(L.r_ev)

if L11_MODE == "final":   # append the eval events exactly as mg_l1_sals MODE=final does
    ev = np.load(f"{L.D}/eval.npz", allow_pickle=False)
    nHt = len(L.h_item)
    assert ev["e_ts"].min() >= C7 and L.e_ts.max() < C7 and ev["h_off"][0] == 0 and L.h_off[-1] == nHt
    L.r_ev = np.concatenate([L.r_ev, ev["r_ev"].astype(np.int64) + nEt]); L.r_user = np.concatenate([L.r_user, ev["r_user"]])
    L.r_item = np.concatenate([L.r_item, ev["r_item"]])
    L.r_click = np.concatenate([L.r_click, np.zeros(len(ev["r_ev"]), L.r_click.dtype)])
    L.e_user = np.concatenate([L.e_user, ev["e_user"]]); L.e_ts = np.concatenate([L.e_ts, ev["e_ts"]])
    L.e_tb = np.concatenate([L.e_tb, ev["e_tb"]]); L.e_dt = np.concatenate([L.e_dt, ev["e_dt"]])
    L.h_off = np.concatenate([L.h_off[:-1], ev["h_off"] + nHt]); L.h_item = np.concatenate([L.h_item, ev["h_item"]])
    L.h_ts = np.concatenate([L.h_ts, ev["h_ts"]])
    L.ev_of_h = np.repeat(np.arange(len(L.e_user)), np.diff(L.h_off)).astype(np.int32); L.hu = L.e_user[L.ev_of_h]
    L.ord_ev = np.argsort(L.r_ev, kind="stable"); L.ev_rows = L.ord_ev.reshape(-1, 10)
    assert (L.ev_rows[nEt:] >= nRt).all() and (L.e_user[L.r_ev] == L.r_user).all()
    assert len(ev["r_ev"]) == 529390
    del ev

# ---- the cache rows whose own cutoff is c_d
if DAYI == TEST_DAY:
    if L11_MODE == "val":
        keys = np.load(f"{CACHE}/{PRE}Rva.npy").astype(np.int64); gidx = keys                 # train-row indices
        end = C7
    else:
        keys = np.load(f"{CACHE}/final_Rev.npy").astype(np.int64); gidx = keys + nRt          # eval.npz rows
        assert len(keys) == 529390 and len(np.unique(keys)) == len(keys) and keys.max() < 529390
        end = np.inf
    assert len(np.unique(keys)) == len(keys)
    log(f"{L11_MODE} test rows: {len(keys):,} (cutoff day {DAYI})")
else:
    Rtr = np.load(f"{CACHE}/{PRE}Rtr.npy").astype(np.int64)
    ets = L.e_ts[L.r_ev[Rtr]]                     # train rows: same indices in the appended arrays
    blk = np.zeros(len(Rtr), int)
    for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):   # = box/xfam.py / box/family.py
        blk[s:] = b + 1
    days = np.unique(blk).tolist()
    assert days == list(range(1, NTR_DAYS + 1)), f"cache blocks {days}, expected 1..{NTR_DAYS} (STEP_H must be 24)"
    end = T0 + (4 if L11_MODE == "val" else 7) * DAY
    for d in days:
        e = ets[blk == d]
        assert (e >= T0 + d * DAY).all() and (e < end).all(), f"block {d} rows outside [c_{d}, end)"
    keys = Rtr[blk == DAYI]; gidx = keys
    assert len(np.unique(keys)) == len(keys), "a training row repeats inside one block"
    log(f"{L11_MODE} training block day {DAYI}: {len(keys):,} rows of {len(Rtr):,}")
    del Rtr, ets, blk

# whole events only, all scored after the cutoff
evs = np.unique(L.r_ev[gidx])
assert len(gidx) == 10 * len(evs) and np.array_equal(np.sort(gidx), np.sort(L.ev_rows[evs].ravel())), \
    "cache rows are not whole 10-row events"
assert (L.e_ts[evs] >= cut).all() and (L.e_ts[evs] < end).all(), "a scored event lies outside [cutoff, end)"
if L11_MODE == "final" and DAYI == TEST_DAY:
    assert (evs >= nEt).all()
else:
    assert (evs < nEt).all()
if SMOKE:
    evs = evs[:2000]
    sel = np.isin(L.r_ev[gidx], evs); keys, gidx = keys[sel], gidx[sel]
    log(f"SMOKE: {len(evs)} events, {len(keys)} rows, SW={L.SW}")

F = L.fit(cut)
assert F["cut"] == cut
X, names, rows = L.event_features(F, evs)
del F
# drop what the cache already has (counts / context / history length) and the no-op fold-in duplicates (HCUT=1:
# dotf == dot0, nfold == 0)
DROPN = {"dot0", "nfold", "u_clk", "u_skip", "i_clk", "i_skip", "i_hist", "i_rimp", "hlen", "dt_last", "h_same", "e_tb", "e_dt"}
kc = [j for j, n in enumerate(names) if n not in DROPN and not n.startswith("i_ctr")]
o = np.argsort(rows); p = np.searchsorted(rows[o], gidx); p = np.minimum(p, len(rows) - 1)
assert (rows[o][p] == gidx).all(), "row join failed"
Xs = X[o[p]][:, kc].astype(np.float32); nm = ["l1_" + names[j] for j in kc]
del X
nbad = int((~np.isfinite(Xs)).sum())
log(f"{len(nm)} columns, {len(keys):,} rows, non-finite cells {nbad}")
if L11_MODE == "val" or DAYI < TEST_DAY:   # labels exist (train rows): a sanity line only, nothing is fitted on it
    from sklearn.metrics import roc_auc_score
    yy = L.r_click[gidx]
    for c in ("l1_cosf", "l1_dotf", "l1_hmax_cos"):
        if c in nm and 0 < yy.mean() < 1:
            log(f"  sanity AUC {c}: {roc_auc_score(yy, np.nan_to_num(Xs[:, nm.index(c)])):.4f}")
cfg = f"K{L.K}_A{L.A}_L{L.LAM}_W{L.WS}_B{L.BIAS}_{L.INIT}_SW{L.SW}_HCUT{L.HCUT}"
os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/mg_l11_{L11_MODE}_c{DAYI}.npz"
np.savez(path + ".tmp.npz", rows=keys, X=Xs, names=np.array(nm), cut=np.int64(cut), mode=L11_MODE, day=DAYI, cfg=cfg)
os.replace(path + ".tmp.npz", path)
log(f"saved {path} ({cfg})")
