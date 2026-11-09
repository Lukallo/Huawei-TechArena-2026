#!/usr/bin/env python3
"""box6: box/family.py (unchanged on disk) exec'd with loop-magpie B18's day-VD hooks (mg_b18_nscale.PATCHES: c_te = T0 + B18_VD
days, expo cache DIR/expo_val_d<VD>.npz, split assert) PLUS box/box3_famx.py's FEXTRA hook (extra exposure columns appended,
rows asserted). Without FEXTRA it is the day-VD control. For the G6 day-6 robustness check (box3 request, 2 Nov 23:33 UTC).
  B18_VD=6 MODE=val DIR=box/work/k20_b18d6 PRE=v6_ NAME=x SEEDS=1,2 [FEXTRA=g6x.npz] python box/box6_famx_d6.py
Needs mg_b18_nscale.py (loop-magpie) in the repo root.
"""
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, root); os.chdir(root)
import mg_b18_nscale as b18  # noqa: E402

src = open("box/family.py").read()
for o, n in b18.PATCHES:
    assert src.count(o) == 1, o[:60]
    src = src.replace(o, n)
fx = open("box/box3_famx.py").read()
hook = 'if int(os.environ.get("EXPO_ONLY", 0)):'
end = "'''\nsrc = src.replace(hook, inject + hook)"
inject = fx[fx.index("inject = '''") + len("inject = '''"):fx.index(end)] if end in fx else None
assert inject and "FEXTRA" in inject, "could not lift the FEXTRA hook from box/box3_famx.py"
assert src.count(hook) == 1
src = src.replace(hook, inject + hook)
if os.environ.get("B6_COMPILE_ONLY"):
    compile(src, "family.py+b18+fextra", "exec"); print("PATCH_OK"); sys.exit(0)
sys.argv = [os.path.join(root, "box/family.py")]
exec(compile(src, "family.py+b18+fextra", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
