#!/usr/bin/env python3
"""R172b (box5): run box/box3_g5_extra.py UNCHANGED except that an EMPTY test block ({PRE}Rva with 0 rows: a twin has no events >= its cut)
yields Ate with 0 rows instead of failing; the training columns Ftr (each block at its own cut) are computed exactly as in the script.
Used ONLY for twin pretraining inputs.   G6=1 MODE=val CACHE=<twin dir> PRE=tw_ VAL_DAY=<D> DATA_DIR=<twin dir> OUT=<npz> python box/box5_g5_on.py
"""
import os, sys
root = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(root, "box3_g5_extra.py")).read()
old = "F = cols(END_TR, Rte, S_te); Ate = np.column_stack([F[n] for n in NAMES]).astype(np.float32)"
assert src.count(old) == 1, "test-block line"
src = src.replace(old, "if len(Rte): " + old + "\nelse: Ate = np.zeros((0, len(NAMES)), np.float32); say('  test block EMPTY (twin): Ate has 0 rows')")
fin = "assert np.isfinite(Ftr).all() and np.isfinite(Ate).all()"
assert src.count(fin) == 1, "finite assert"
# box5 16:5x (declared): on a TWIN, some G6 groups have a zero prior, so box3_g5.py:105 lift = log(c / prior) is 0/0 = NaN; set those
# TWIN-ONLY cells to 0 (= no lift, the neutral log-lift), counted per column / block in the log. Production inputs never go through here.
src = src.replace(fin, "_nf = ~np.isfinite(Ftr)\nif _nf.any():\n    for _j, _n in enumerate(NAMES):\n        if _nf[:, _j].any(): say(f'  NON-FINITE {_n}: {int(_nf[:, _j].sum()):,} rows -> 0 (neutral); by block ' + str([(int(d), int(_nf[blk == d, _j].sum())) for d in np.unique(blk)]))\n    say(f'  twin non-finite G6 cells set to 0: {int(_nf.sum()):,} of {_nf.size:,} ({_nf.mean():.2e})'); Ftr[_nf] = 0.0\n" + fin)
sys.argv = [os.path.join(root, "box3_g5_extra.py")] + sys.argv[1:]; sys.path.insert(0, root)
exec(compile(src, "box3_g5_extra.py+empty-test", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
