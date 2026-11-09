#!/usr/bin/env python3
"""box6 S4: combine the 2-fold x 2-seed teacher OOF predictions into <leg>_teacher_oof.npy in {PRE}Rtr order.
usage: LEG=va|d6|ev OUTDIR=box/work/s4 python box/box6_s4_combine.py
"""
import os, json
import numpy as np
from sklearn.metrics import roc_auc_score as AUC

LEG = os.environ["LEG"]; OUTDIR = os.environ.get("OUTDIR", "box/work/s4")
P = {"va": ("box/work/k20", "v_"), "d6": ("box/work/i2c_k20_d6", "d6_"), "ev": ("box/work/k20", "final_")}[LEG]
DATA, PRE = P
ytr = np.load(f"{DATA}/{PRE}ytr.npy"); Rtr = np.load(f"{DATA}/{PRE}Rtr.npy")
n = len(ytr); oof = np.zeros(n, np.float64); cnt = np.zeros(n, np.int8)
for fold in (0, 1):
    ps = []
    rows = None
    for seed in (0, 1):
        r = np.load(f"{OUTDIR}/{LEG}_fold{fold}_seed{seed}_rows.npy")
        p = np.load(f"{OUTDIR}/{LEG}_fold{fold}_seed{seed}_p.npy")
        assert len(r) == len(p)
        if rows is None: rows = r
        else: assert np.array_equal(rows, r), "fold rows differ between seeds"
        ps.append(p)
    pp = np.mean(ps, 0)
    oof[rows] += pp; cnt[rows] += 1
assert (cnt == 1).all(), f"coverage {int((cnt==1).sum())}/{n}"
yy = ytr.astype(int)
print(f"{LEG}: rows {n:,}, OOF AUC {AUC(yy, oof):.5f}, mean {oof.mean():.4f}")
np.save(f"{OUTDIR}/{LEG}_teacher_oof.npy", oof.astype(np.float32))
json.dump(dict(leg=LEG, rows=int(n), auc=float(AUC(yy, oof)), mean=float(oof.mean()),
               folds={str(f): float(AUC(yy[np.load(f'{OUTDIR}/{LEG}_fold{f}_seed0_rows.npy')], oof[np.load(f'{OUTDIR}/{LEG}_fold{f}_seed0_rows.npy')])) for f in (0, 1)}),
          open(f"{OUTDIR}/{LEG}_teacher_oof.json", "w"), indent=1)
print("COMBINE_DONE")
