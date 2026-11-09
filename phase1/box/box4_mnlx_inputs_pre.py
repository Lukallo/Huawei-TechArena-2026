#!/usr/bin/env python3
# box4 copy of box3_mnlx_inputs.py with EXPO_NPZ / PRE knobs (R170 C3 origin); otherwise identical.
"""Build the MNL exposure-branch inputs for box/box3_mnlx.py: the lineage's expo_{mode}.npz columns (Q11 + Q23, as family.py
caches them, raw, unscaled: r5b_slatenet_expo.py's prep() scales them) with the G6 columns appended (box3_g5_extra.py G6=1 file),
rows asserted equal to the lineage cache rows. float32 .npy outputs.
  MODE=val   DIR=box/work/k24 G6X=box/work/box3/g6x_val.npz   OUT=box/work/box3/mx_g6 python box/box3_mnlx_inputs.py  -> OUT_tr.npy, OUT_va.npy
  MODE=final DIR=box/work/k24 G6X=box/work/box3/g6x_final.npz OUT=box/work/box3/mx_g6 python box/box3_mnlx_inputs.py  -> OUT_ftr.npy, OUT_fev.npy
G6X empty -> the control (exposure columns only).
"""
import os

import numpy as np

MODE, DIR, OUT = os.environ.get("MODE", "val"), os.environ["DIR"], os.environ["OUT"]; G6X = os.environ.get("G6X", "")
z = np.load(os.environ.get("EXPO_NPZ", f"{DIR}/expo_{MODE}.npz")); Ftr, Ate = z["Ftr"], z["Ate"]   # box4: EXPO_NPZ for non-default prefixes
_P = os.environ.get('PRE', 'v_'); Rtr = np.load(f"{DIR}/{_P if MODE == 'val' else 'final_'}Rtr.npy"); Rte = np.load(f"{DIR}/{_P + 'Rva' if MODE == 'val' else 'final_Rev'}.npy")   # box4: PRE
assert len(Ftr) == len(Rtr) and len(Ate) == len(Rte), "expo rows != cache rows"
if G6X:
    g = np.load(G6X)
    assert str(g["mode"]) == MODE and np.array_equal(g["Rtr"], Rtr) and np.array_equal(g["Rte"], Rte), "G6X rows != cache rows"
    Ftr, Ate = np.hstack([Ftr, g["Ftr"]]), np.hstack([Ate, g["Ate"]])
a, b = ("tr", "va") if MODE == "val" else ("ftr", "fev")
np.save(f"{OUT}_{a}.npy", Ftr.astype(np.float32)); np.save(f"{OUT}_{b}.npy", Ate.astype(np.float32))
print(f"{MODE}: {Ftr.shape} train, {Ate.shape} test -> {OUT}_{a}.npy, {OUT}_{b}.npy")
