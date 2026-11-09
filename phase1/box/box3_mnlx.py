#!/usr/bin/env python3
"""Run r5b_slatenet_expo.py (unchanged) with its exposure-branch inputs taken from env paths instead of the hard-coded
data/r5b_expo_*.npy: EXPO_TR, EXPO_VA (val) / EXPO_TR, EXPO_EV (final). Rows must follow {PRE}Rtr / {PRE}Rva (or final_*).
  EXPO_TR=a.npy EXPO_VA=b.npy LOSS=mnl SEED=0 TAG=x DATA_DIR=box/work/k24 CACHE_PRE=v_ python box/box3_mnlx.py val
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(root, "r5b_slatenet_expo.py")).read()
for old, env in (('"data/r5b_expo_spec_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_spec_va.npy"', "EXPO_VA"),
                 ('"data/r5b_expo_final_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_final_ev.npy"', "EXPO_EV")):
    assert old in src, old
    src = src.replace(old, f'os.environ["{env}"]')
sys.argv = [os.path.join(root, "r5b_slatenet_expo.py")] + sys.argv[1:]
sys.path.insert(0, root)
exec(compile(src, "r5b_slatenet_expo.py+env", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
