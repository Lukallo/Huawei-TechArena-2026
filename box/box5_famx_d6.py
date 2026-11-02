#!/usr/bin/env python3
"""box5: G6 vs control on a VAL_DAY=6 cache (box3 23:32 UTC robustness check of the final pick's G6 dependence).

box/family.py is NOT edited. Its source gets mg_b18_nscale.py's three asserted day-6 patches (c_te = T0 + B18_VD days,
expo cache DIR/expo_val_d<VD>.npz, an assert that the cache IS a VAL_DAY=B18_VD split) PLUS box/box3_famx.py's FEXTRA
injection (extra columns appended to the exposure block, rows asserted equal to the cache rows). Without FEXTRA = control.

  B18_VD=6 MODE=val DIR=box/work/k24_b18d6 PRE=v6_ NAME=box5_d6g6 SEEDS=1,2 NMAX=960 \
    FEXTRA=box/work/k24_b18d6/box5_g6x_d6.npz python box/box5_famx_d6.py
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)
assert os.environ.get("MODE", "val") == "val", "day-6 check is val-only"
import mg_b18_nscale as B  # noqa: E402  (repo-root copy from loop-magpie@7ea6b1c, JOB-magpie-39)

src = open(os.path.join(root, "box/family.py")).read()
for o, n in B.PATCHES:
    assert src.count(o) == 1, f"B18 patch anchor not unique: {o[:60]}"
    src = src.replace(o, n)
famx = open(os.path.join(root, "box/box3_famx.py")).read()
inject = famx[famx.index("inject = '''") + len("inject = '''"):famx.index("'''\nsrc = src.replace")]
hook = 'if int(os.environ.get("EXPO_ONLY", 0)):'
assert src.count(hook) == 1 and "_FX = os.environ.get(\"FEXTRA\"" in inject
src = src.replace(hook, inject + hook)
sys.argv = [os.path.join(root, "box/family.py")]
exec(compile(src, "family.py+b18d6+fextra", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
