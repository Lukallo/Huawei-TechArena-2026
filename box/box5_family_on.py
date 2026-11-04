#!/usr/bin/env python3
"""R172b (box5): run box/family.py UNCHANGED except that its two hard-coded data paths ("data/train.npz", "data/eval.npz") come from
FAM_DATA (a twin dir), so EXPO_ONLY=1 computes the exposure features (expo_val_{PRE}.npz: Ftr per training block at its own cut) on the
TWIN's impressions instead of the real ones. Same pattern as box3_mnlx.py (source substitution, asserted unique). Used ONLY for twin
pretraining inputs; the real arms keep using box/family.py itself.
  FAM_DATA=<twin dir> EXPO_ONLY=1 MODE=val DIR=<twin cache dir> PRE=pt_ VAL_CDAY=<cut day> NAME=x python box/box5_family_on.py
"""
import os
import sys

root = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(root, "family.py")).read()
FD = os.environ["FAM_DATA"].rstrip("/")
for old in ('np.load("data/train.npz")', 'np.load("data/eval.npz")'):
    assert src.count(old) == 1, (old, src.count(old))
    src = src.replace(old, f'np.load("{FD}/{old.split("/")[1][:-2]}")')
assert int(os.environ.get("EXPO_ONLY", 0)) == 1, "box5_family_on.py is for EXPO_ONLY=1 twin exposure inputs only"
# A twin has no events >= its cut, so its {PRE}Rva is EMPTY, and family.py's test-side exposure (Ate, DISCARDED for pretraining) fails on 0 rows.
# Placeholder: if Rva is empty, use the twin's LAST event (10 rows) as the test block; only Ftr (per training block, at its own cut) is used.
old_rte = 'Rte = np.load(f"{DIR}/{PRE}Rva.npy")'
assert src.count(old_rte) == 1, "Rva line"
src = src.replace(old_rte, '_rv = np.load(f"{DIR}/{PRE}Rva.npy"); Rte = _rv if len(_rv) else np.arange(len(T["r_ev"]) - 10, len(T["r_ev"]))')
sys.argv = [os.path.join(root, "family.py")] + sys.argv[1:]
sys.path.insert(0, root)
exec(compile(src, "family.py+FAM_DATA", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
