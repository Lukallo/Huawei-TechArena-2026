#!/usr/bin/env python3
"""fm-discoverer D2e (1 Nov night): blend and per-family within AUC by exact h_len 0..6 (pool, VAL_DAY=4). Is the flat
k = 1 -> 2 step in every family, and is it significant (event bootstrap, 200 draws)? < 1 GB, ~1 min. Output: fm_d2_hcurve.out."""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + ""))
import numpy as np
from fm_cohorts import load_pool, val_cohorts, within_auc, W0, POOL, rk

z = np.load(POOL); y, ri, blend, rg = load_pool(); E = len(y) // 10
T = {k: np.load((_FMR + "/data/train.npz"))[k] for k in ("r_ev", "r_user", "e_user", "e_ts", "h_off")}
coh, cv = val_cohorts(T, ri); hl = cv["hl"].reshape(E, 10)[:, 0]
fams = {k: rk(z[f"va_{k}"]) for k in W0}; fams["blend"] = blend
print("within AUC by exact h_len (events: " + " ".join(f"h{k}={int((hl == k).sum())}" for k in range(7)) + ")")
for nm, s in fams.items():
    print(f"  {nm:22s} " + " ".join(f"h{k}:{within_auc(s, y, np.repeat(hl == k, 10)):.3f}" for k in range(7))
          + f"  h20:{within_auc(s, y, np.repeat(hl == 20, 10)):.3f}")
rng = np.random.default_rng(0); Y = y.reshape(E, 10); B = blend.reshape(E, 10)


def wa(idx):
    S = B[idx]; Yc = Y[idx]; hc = Yc.sum(1) == 1; S, Yc = S[hc], Yc[hc]; sp = S[Yc == 1]
    return ((S < sp[:, None]).sum(1) + 0.5 * ((S == sp[:, None]).sum(1) - 1)).mean() / 9


i1 = np.where(hl == 1)[0]; i2 = np.where(hl == 2)[0]; i3 = np.where(hl == 3)[0]
d12 = [wa(rng.choice(i2, len(i2))) - wa(rng.choice(i1, len(i1))) for _ in range(200)]
d23 = [wa(rng.choice(i3, len(i3))) - wa(rng.choice(i2, len(i2))) for _ in range(200)]
print(f"blend: within(h2) - within(h1) = {wa(i2) - wa(i1):+.4f} (bootstrap SE {np.std(d12):.4f}); "
      f"within(h3) - within(h2) = {wa(i3) - wa(i2):+.4f} (SE {np.std(d23):.4f})")
