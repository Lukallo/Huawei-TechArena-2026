#!/usr/bin/env python3
"""box4 R172b: the MNL exposure-branch TRAINING input (EXPO_TR) of box4_mnlx_g6s23s4 on a TRAINING-ONLY twin K24 cache.

The shipped member's inputs come from three scripts that all expect a test block, which a twin cache (pipeline.py TRAIN_ONLY=1)
does not have:  family.py (expo Q11 + Q23 columns, EXPO_ONLY=1)  ->  box3_g5_extra.py G6=1 (the 35 G6 columns)  ->  box3_mnlx_inputs.py (hstack).
This script runs the first two VERBATIM (exec of their source) with source substitutions that only
  (a) point the data loads at the twin dir (train.npz / eval.npz = the fmt's dummy eval), and
  (b) replace the test-block loads with a 10-row dummy taken from the training rows (its features are computed and discarded;
      the training-side features, the only part written, do not read the test block at all),
then hstacks expo Ftr + G6 Ftr exactly as box3_mnlx_inputs.py does and asserts: rows == twin {PRE}Rtr, column names == the real
cache's expo / G6 names, every training target lies before the twin cut, finite values.
  TWD=<twin data dir: train.npz, eval.npz> TWC=<twin cache dir: {PRE}Xtr/ytr/Rtr/cols.txt> PRE=v_|d6_|final_ LEG=4|6|7
  REAL_EXPO=box/work/k24/expo_val.npz REAL_G6=box/work/box4_g6x_val.npz OUT=<path>_tr.npy python box/box4_twin_mxin.py
SELFTEST: run on a scratch dir that symlinks the REAL v_ cache (LEG=4, TWD=data); the output must equal box/work/box4/mx_g6_tr.npy (72b5cafd).
"""
import os
import sys

import numpy as np

H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TWD, TWC, PRE, LEG, OUT = os.environ["TWD"], os.environ["TWC"], os.environ["PRE"], int(os.environ["LEG"]), os.environ["OUT"]
DAY, T0 = 86400, 1737331200; CUT = T0 + LEG * DAY
assert PRE in ("v_", "d6_", "final_") and LEG in (4, 6, 7)


def run(path, subs, env):
    src = open(path).read()
    for old, new in subs:
        assert src.count(old) == 1, f"{os.path.basename(path)}: substitution target not unique: {old[:60]!r}"
        src = src.replace(old, new)
    os.environ.update(env)
    g = {"__name__": "__main__", "__file__": path}   # fresh namespace: the exec'd scripts must not clobber this script's OUT / PRE / T
    try:
        exec(compile(src, path, "exec"), g)
    except SystemExit as e:
        assert e.code in (0, None), f"{path} exited {e.code}"


# 1) family.py, val branch (MODE=val, PRE, VAL_CDAY=LEG), EXPO_ONLY: writes TWC/expo_val[_PRE].npz (Ftr = training side)
fam_subs = [
    ('T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))',
     'T = dict(np.load(os.environ["TWD"] + "/train.npz")); E = dict(np.load(os.environ["TWD"] + "/eval.npz"))'),
    ('    Xte = np.load(f"{DIR}/{PRE}Xva.npy"); Rte = np.load(f"{DIR}/{PRE}Rva.npy"); yte = np.load(f"{DIR}/{PRE}yva.npy")\n',
     '    Xte = None; Rte = Rtr[-10:].copy(); yte = None   # box4 twin: no test block in a TRAIN_ONLY cache (dummy, discarded)\n'),
]
XC = f"{TWC}/expo_val.npz" if PRE == "v_" else f"{TWC}/expo_val_{PRE}.npz"
if not os.path.exists(XC):
    run(f"{H}/box/family.py", fam_subs, dict(MODE="val", DIR=TWC, NAME="box4_twin", PRE=PRE, VAL_CDAY=str(LEG), EXPO_ONLY="1"))
z = np.load(XC); Fx, nx = z["Ftr"], [str(s) for s in z["names"]]

# 2) box3_g5_extra.py G6=1, val branch with VAL_DAY=LEG (NTR_DAYS = LEG-1 training blocks)
G6X = f"{TWC}/box4_twin_g6x_{PRE}.npz"
g6_subs = [
    ('    Rte = np.load(f"{CACHE}/{PRE}Rva.npy").astype(np.int64); S_te = T\n',
     '    Rte = Rtr[-10:].copy(); S_te = T   # box4 twin: dummy test rows (discarded)\n'),
    ('F = cols(END_TR, Rte, S_te); Ate',
     'F = cols(int(S_te["e_ts"][S_te["r_ev"][Rte]].min()), Rte, S_te); Ate'),
]
if not os.path.exists(G6X):
    run(f"{H}/box/box3_g5_extra.py", g6_subs, dict(MODE="val", CACHE=TWC, PRE=PRE, OUT=G6X, DATA_DIR=TWD, G6="1", VAL_DAY=str(LEG)))
g = np.load(G6X); Fg, ng = g["Ftr"], [str(s) for s in g["names"]]

# 3) asserts + hstack (box3_mnlx_inputs.py order: expo columns, then G6)
Rtr = np.load(f"{TWC}/{PRE}Rtr.npy")
T = dict(np.load(f"{TWD}/train.npz")); ets = T["e_ts"][T["r_ev"][Rtr]]
assert len(Fx) == len(Rtr) == len(Fg) and np.array_equal(g["Rtr"], Rtr), "expo / G6 rows != twin Rtr"
assert int(ets.max()) < CUT, f"twin training target at/after the cut: {int(ets.max())} vs {CUT}"
if os.environ.get("REAL_EXPO"):
    assert nx == [str(s) for s in np.load(os.environ["REAL_EXPO"])["names"]], "expo names != real cache"
if os.environ.get("REAL_G6"):
    assert ng == [str(s) for s in np.load(os.environ["REAL_G6"])["names"]], "G6 names != real member"
X = np.hstack([Fx, Fg]).astype(np.float32); assert np.isfinite(X).all(), "non-finite twin EXPO_TR"
np.save(OUT, X)
print(f"TWIN_MXIN_OK {OUT}: {X.shape} (expo {Fx.shape[1]} + G6 {Fg.shape[1]}), rows {len(Rtr):,}, max target ts {int(ets.max())} < cut {CUT}")
