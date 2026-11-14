
import numpy as np
def scores(p, valid):                      # prefers every INVALID candidate
    return np.where(valid, 0.01, 0.99)
def ranked(out, solver, idx):              # and ranks a non-catalogue id, a delisted and a not-yet-valid item first
    cat, t = solver.cat, solver.x["t"]
    res = []
    for lst, r in zip(out, idx):
        bad = [k for k in cat.keys[:400] if not cat.valid1(cat.index[k], t[r])][:2]
        res.append(["NOT_IN_CATALOGUE_123"] + bad + lst)
    return res
