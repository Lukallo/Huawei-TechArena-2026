#!/usr/bin/env python3
"""F2 NO-LAG (Marsellus 19:13): box3_mnlx.py (r5b_slatenet_expo.py unchanged + env expo paths) with the base X columns whose
name matches DROP (default ^(hrs_since_cut|u_since_last_imp_h)$, names from {DATA_DIR}/cols.txt) removed from {PRE}Xtr / {PRE}Xva /
final_Xtr / final_Xev at load. Everything else (expo branch, seeds, epochs, rows) as shipped.
"""
import os, re, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(root, "r5b_slatenet_expo.py")).read()
for old, env in (('"data/r5b_expo_spec_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_spec_va.npy"', "EXPO_VA"),
                 ('"data/r5b_expo_final_tr.npy"', "EXPO_TR"), ('"data/r5b_expo_final_ev.npy"', "EXPO_EV")):
    assert old in src, old; src = src.replace(old, f'os.environ["{env}"]')
n = 0
for x in ('np.load(f"{DATA}/{PRE}Xtr.npy", mmap_mode="r")', 'np.load(f"{DATA}/{PRE}Xva.npy")', 'np.load(f"{DATA}/final_Xtr.npy", mmap_mode="r")', 'np.load(f"{DATA}/final_Xev.npy")'):
    assert src.count(x) == 1, x; src = src.replace(x, f"_NOLAG({x})"); n += 1
DATA = os.environ["DATA_DIR"]; cols = [c.strip() for c in open(f"{DATA}/cols.txt") if c.strip()]
LAG6 = ["hrs_since_cut", "u_since_last_imp_h", "h_since_last_h", "h_span_h", "in_hist_age_h", "h_n_1d"]   # Zed 19:14 full lag set
DROP = os.environ.get("DROP", "^(" + "|".join(LAG6) + ")$"); KEEP = [j for j, c in enumerate(cols) if not re.search(DROP, c)]
dropped = [c for c in cols if re.search(DROP, c)]; assert sorted(dropped) == sorted(LAG6) or os.environ.get("DROP"), dropped
import numpy as _np
def _NOLAG(X):
    assert X.shape[1] == len(cols), (X.shape, len(cols)); return _np.ascontiguousarray(X[:, KEEP])
print(f"NOLAG: dropped {dropped} ({len(cols)} -> {len(KEEP)} base cols), {n} load sites patched", flush=True)
sys.argv = [os.path.join(root, "r5b_slatenet_expo.py")] + sys.argv[1:]; sys.path.insert(0, root)
exec(compile(src, "r5b_slatenet_expo.py+env+nolag", "exec"), {"__name__": "__main__", "__file__": sys.argv[0], "_NOLAG": _NOLAG})
