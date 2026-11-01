"""loop-wasabi box helper (logic of logs_wasabi/a0_verify.py).

  align:   python box/wasabi_align.py align FAM BAG.npy RVA.npy YVA.npy OUTDIR [--ref va_tsfx24g]
           -> OUTDIR/va_FAM.npy in the pool's va_rowidx order (479,090 rows) + OUTDIR/wasabi_Rva.npy (= va_rowidx);
              checks every pool row is present and labels agree; prints AUC and Spearman vs the pool column --ref
              (sanity for a rebuild of tsfx24g: >= 0.99).
  compare: python box/wasabi_align.py compare ARM.npy CTL.npy RVA.npy YVA.npy VAL_DAY
           -> arm vs control on the full val rows: AUC delta with a 200-draw event bootstrap, and by delay cohort
              (hours from the val cutoff: 0-24, 24-48, 48-72).
Pool: $POOL (default data/pool/pool_r6_rg.npz). Rows are train-row indices, events of 10 consecutive rows.
"""
import os
import sys

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

POOL = os.environ.get("POOL", "data/pool/pool_r6_rg.npz")


def boot(y, a, b, nrep=200, seed=0):
    nE = len(y) // 10; rng = np.random.default_rng(seed); d = []
    for _ in range(nrep):
        r = (rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel()
        d.append(roc_auc_score(y[r], a[r]) - roc_auc_score(y[r], b[r]))
    return np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)


def align(fam, bag, rva, yva, out, ref="va_tsfx24g"):
    z = np.load(POOL); ri, y = z["va_rowidx"], z["y_va"]
    p, R, yv = np.load(bag), np.load(rva), np.load(yva)
    assert len(p) == len(R) == len(yv), (len(p), len(R), len(yv))
    pos = {r: i for i, r in enumerate(R.tolist())}
    miss = sum(r not in pos for r in ri.tolist())
    print(f"[{fam}] local rows {len(R):,}, pool rows {len(ri):,}, pool rows missing locally: {miss}")
    assert miss == 0, "pool rows missing from the local Rva: not the VAL_DAY=4 cache?"
    idx = np.array([pos[r] for r in ri.tolist()])
    assert (yv[idx] == y).all(), "labels disagree on pool rows"
    os.makedirs(out, exist_ok=True)
    np.save(f"{out}/va_{fam}.npy", p[idx].astype(np.float64)); np.save(f"{out}/wasabi_Rva.npy", ri)
    msg = f"[{fam}] AUC full-val {roc_auc_score(yv, p):.5f} | pool rows {roc_auc_score(y, p[idx]):.5f}"
    if ref in z.files:
        q = z[ref]; rho = spearmanr(p[idx], q).correlation
        A = p[idx].reshape(-1, 10).argsort(1).argsort(1); B = q.reshape(-1, 10).argsort(1).argsort(1)
        w = np.mean([np.corrcoef(A[i], B[i])[0, 1] for i in range(0, len(A), 7)])
        msg += (f" | pool {ref} {roc_auc_score(y, q):.5f} | SPEARMAN vs {ref} global {rho:.5f}, within-event "
                f"{w:.4f} -> {'PASS' if rho >= 0.99 else 'FAIL'} (>= 0.99)")
    print(msg, flush=True); print(f"[{fam}] wrote {out}/va_{fam}.npy ({len(idx):,} rows, pool va_rowidx order)")


def compare(arm, ctl, rva, yva, vd):
    a, b, R, y = np.load(arm), np.load(ctl), np.load(rva), np.load(yva)
    assert len(a) == len(b) == len(R) == len(y)
    T = np.load("data/train.npz"); ts = T["e_ts"][T["r_ev"][R]]
    dl = (ts - (1737331200 + vd * 86400)) / 3600.0
    m, lo, hi = boot(y, a, b)
    print(f"ARM vs CONTROL full val ({len(y):,} rows): {roc_auc_score(y, a):.5f} vs {roc_auc_score(y, b):.5f}: "
          f"{m:+.5f} [{lo:+.5f}, {hi:+.5f}]")
    for l0, l1 in ((0, 24), (24, 48), (48, 72)):
        k = (dl >= l0) & (dl < l1)
        if k.sum() < 1000 or y[k].min() == y[k].max():
            continue
        kk = np.flatnonzero(k); assert len(kk) % 10 == 0  # whole events
        m, lo, hi = boot(y[kk], a[kk], b[kk])
        print(f"  delay {l0:2d}-{l1:2d} h ({len(kk) // 10:,} events): {roc_auc_score(y[kk], a[kk]):.5f} vs "
              f"{roc_auc_score(y[kk], b[kk]):.5f}: {m:+.5f} [{lo:+.5f}, {hi:+.5f}]")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "align":
        ref = a[a.index("--ref") + 1] if "--ref" in a else "va_tsfx24g"
        align(*a[1:6], ref=ref)
    elif a[0] == "compare":
        compare(*a[1:5], int(a[5]))
    else:
        sys.exit(__doc__)
