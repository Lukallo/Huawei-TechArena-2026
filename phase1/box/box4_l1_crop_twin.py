#!/usr/bin/env python3
"""box4 L1 HISTORY-CROPPING twin (pre-registered c17fab78): REAL train.npz + duplicates of a 30 % sample (default_rng(0)) of train events
with e_ts < C_L whose own history has >= 5 entries; duplicate j = same slate / labels / e_ts / e_tb / e_dt, NEW pseudo-user id NU + j,
history cut to its last k = j mod 3 entries (k in {0, 1, 2}); meta n_users = NU + n_dup; the REAL eval.npz is linked unchanged.
Layout guarantees (asserted): real ROWS keep their indices (duplicate rows are appended after them, so the real caches' Rva / d6 / Rev row
sets carry over); EVENTS stay sorted by e_ts (each duplicate is merged right after its original, stable); every duplicate is < C_L.
  LEG=4|6|7 OUT=box/work/l1/tw4 python box/box4_l1_crop_twin.py
"""
import json
import os
import shutil

import numpy as np

DAY, T0 = 86400, 1737331200
LEG, OUT = int(os.environ["LEG"]), os.environ["OUT"]; C = T0 + LEG * DAY; HMIN = 5
AUG = os.environ.get("AUG", "crop"); assert AUG in ("crop", "drop")   # S1 (box4 17:2x prereg): AUG=drop = per-click drop, 40 % sample
FRAC = 0.30 if AUG == "crop" else 0.40
os.makedirs(OUT, exist_ok=True)
T = dict(np.load("data/train.npz")); meta = dict(np.load("data/meta.npz")); NU = int(meta["n_users"])
ne, nr = len(T["e_ts"]), len(T["r_ev"]); hl = np.diff(T["h_off"])
assert np.all(np.diff(T["e_ts"]) >= 0) and int(T["e_user"].max()) < NU

cand = np.flatnonzero((T["e_ts"] < C) & (hl >= HMIN))
pick = np.sort(np.random.default_rng(0).choice(cand, int(FRAC * len(cand)), replace=False)); nd = len(pick); j = np.arange(nd); k = j % 3
print(f"leg {LEG}: {len(cand):,} candidate events (e_ts < C{LEG}, history >= {HMIN}) -> {nd:,} duplicates; k counts {np.bincount(k).tolist()}")

if AUG == "crop":   # L1: the LAST k entries of the original's CSR row (rows are time-ascending)
    d_len = np.minimum(k, hl[pick]); d_start = T["h_off"][pick + 1] - d_len
    d_idx = np.concatenate([np.arange(s, s + n) for s, n in zip(d_start, d_len)]) if d_len.sum() else np.zeros(0, np.int64)
else:              # S1: each entry kept independently with prob q_j = (0.2, 0.4, 0.6)[j mod 3], rng 1, order preserved
    qv = np.array([0.2, 0.4, 0.6])[j % 3]; rng1 = np.random.default_rng(1); keeps = []
    for jj, e in enumerate(pick):
        a, b = T["h_off"][e], T["h_off"][e + 1]; keeps.append(np.arange(a, b)[rng1.random(b - a) < qv[jj]])
    d_len = np.array([len(x) for x in keeps], np.int64); d_idx = np.concatenate(keeps) if d_len.sum() else np.zeros(0, np.int64)
d_hitem, d_hts = T["h_item"][d_idx], T["h_ts"][d_idx]

# merged event order: real events 0..ne-1 then duplicates ne..ne+nd-1, stable-sorted by e_ts (a duplicate follows its original)
e_ts_all = np.r_[T["e_ts"], T["e_ts"][pick]]
order = np.argsort(e_ts_all, kind="stable"); inv = np.empty_like(order); inv[order] = np.arange(len(order))
E = {}
E["e_ts"] = e_ts_all[order]
E["e_user"] = np.r_[T["e_user"], (NU + j).astype(np.int32)][order].astype(np.int32)
for f in ("e_tb", "e_dt"):
    E[f] = np.r_[T[f], T[f][pick]][order].astype(T[f].dtype)
lens_all = np.r_[hl, d_len][order]
starts_all = np.r_[T["h_off"][:-1], len(T["h_item"]) + np.r_[0, np.cumsum(d_len)[:-1]]][order]
H_item_all, H_ts_all = np.r_[T["h_item"], d_hitem], np.r_[T["h_ts"], d_hts]
gidx = np.concatenate([np.arange(s, s + n) for s, n in zip(starts_all, lens_all)])
E["h_item"] = H_item_all[gidx].astype(T["h_item"].dtype); E["h_ts"] = H_ts_all[gidx].astype(T["h_ts"].dtype)
E["h_off"] = np.r_[0, np.cumsum(lens_all)].astype(T["h_off"].dtype)

# rows: real rows keep their indices; duplicate rows appended (10 per duplicate, in the original's row order)
ev_rows = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10); assert np.all(T["r_ev"][ev_rows] == np.arange(ne)[:, None])
drow = ev_rows[pick].ravel()
E["r_ev"] = inv[np.r_[T["r_ev"].astype(np.int64), np.repeat(ne + j, 10)]].astype(np.int32)
E["r_user"] = np.r_[T["r_user"], np.repeat(NU + j, 10)].astype(np.int32)
E["r_item"] = np.r_[T["r_item"], T["r_item"][drow]].astype(T["r_item"].dtype)
E["r_click"] = np.r_[T["r_click"], T["r_click"][drow]].astype(T["r_click"].dtype)

# asserts
assert np.all(np.diff(E["e_ts"]) >= 0)
assert np.array_equal(E["r_item"][:nr], T["r_item"]) and np.array_equal(E["r_click"][:nr], T["r_click"])
assert np.array_equal(E["e_ts"][E["r_ev"][:nr]], T["e_ts"][T["r_ev"]]) and np.array_equal(E["e_user"][E["r_ev"][:nr]], T["e_user"][T["r_ev"]])
re_ = E["r_ev"][:nr]; assert all(np.array_equal(E["h_item"][E["h_off"][a]:E["h_off"][a + 1]], T["h_item"][T["h_off"][b]:T["h_off"][b + 1]])
                                 for a, b in zip(re_[::99991], T["r_ev"][::99991])), "real histories moved"
assert int(E["e_ts"][E["r_ev"][nr:]].max()) < C and int(E["e_user"].max()) == NU + nd - 1
np.savez(f"{OUT}/train.npz", **E)
meta2 = dict(meta); meta2["n_users"] = np.array(NU + nd); np.savez(f"{OUT}/meta.npz", **meta2)
for f in ("eval.npz",):
    if not os.path.exists(f"{OUT}/{f}"):
        os.symlink(os.path.abspath(f"data/{f}"), f"{OUT}/{f}")
json.dump(dict(leg=LEG, aug=AUG, cut=C, frac=FRAC, hmin=HMIN, n_cand=int(len(cand)), n_dup=int(nd), NU=NU, n_real_rows=nr, k_counts=np.bincount(k).tolist()),
          open(f"{OUT}/l1_twin.json", "w"), indent=1)
print(f"L1_TWIN_OK {OUT}: events {ne:,} + {nd:,}, rows {nr:,} + {10 * nd:,}, history entries + {int(d_len.sum()):,}, n_users {NU + nd:,}")
