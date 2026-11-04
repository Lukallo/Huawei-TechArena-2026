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
sys.argv = [os.path.join(root, "box3_g5_extra.py")] + sys.argv[1:]; sys.path.insert(0, root)
exec(compile(src, "box3_g5_extra.py+empty-test", "exec"), {"__name__": "__main__", "__file__": sys.argv[0]})
