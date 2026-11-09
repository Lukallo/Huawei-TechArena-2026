#!/usr/bin/env python3
"""Run box/family.py (unchanged) with extra columns appended to its exposure block.
FEXTRA=<npz from box/box3_g5_extra.py for this MODE and DIR> adds its Ftr/Ate columns (rows asserted equal to the cache rows).
  FEXTRA=box/work/box3/g6x_val.npz MODE=val DIR=box/work/k24 NAME=box3_k24g6 python box/box3_famx.py
Without FEXTRA it is plain family.py (the control).
"""
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "family.py")).read()
hook = 'if int(os.environ.get("EXPO_ONLY", 0)):'
assert src.count(hook) == 1
inject = '''_FX = os.environ.get("FEXTRA", "")
if _FX:
    _z = np.load(_FX)
    assert str(_z["mode"]) == MODE and np.array_equal(_z["Rtr"], Rtr) and np.array_equal(_z["Rte"], Rte), "FEXTRA rows != cache rows"
    Ftr = np.hstack([Ftr, _z["Ftr"]]); Ate = np.hstack([Ate, _z["Ate"]]); names = names + [str(x) for x in _z["names"]]
    say(f"FEXTRA {_FX}: +{_z['Ftr'].shape[1]} columns -> {len(names)}")
'''
src = src.replace(hook, inject + hook)
sys.argv = [os.path.join(here, "family.py")]
exec(compile(src, "family.py+extra", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
