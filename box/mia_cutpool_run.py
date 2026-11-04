#!/usr/bin/env python3
"""mia: run ANY script that does `import box1_gridA as GA` (e.g. hattori's tools/hattori/r153d_taste_drift.py) on the
DEDUPED, future-free Rocchio pool (POOL=cut of box/mia_gA_clean.py), without editing that script.

  python box/mia_cutpool_run.py <script.py> [script args...]        (env POOL=cut|uniq|orig, default cut; script's own env as usual)
  e.g. BASE=<candidate va> ANTI10=box/work/gA_clean/cut/box1_r153anti10_add_cut_va.npy \
       python box/mia_cutpool_run.py tools/hattori/r153d_taste_drift.py 64

How: imports box1_gridA once (its top level runs as usual), replaces its module-level pool GA.cu / GA.ci / GA.ct (gridA.py:22) by
  cut : history entries h_ts < C4 only from train events with e_ts < C4 OR the pool's val events (their own visible histories),
        + label clicks < C4, then np.unique on (user, item, ts)
  uniq: box1's set, np.unique on (user, item, ts)
then recomputes the pool-dependent GA features (taste_r25, taste_sph Rocchio; u_lclk; u_warm denominator) in GA.F / GA.Fz and
runs the target script as __main__ in the same process, so its `import box1_gridA` gets the patched module.
Va side (C4) only: box1_gridA is a va-only module. ev / d6 columns of a winner: build with box/mia_gA_clean.py's pool.
"""
import os
import runpy
import sys

import numpy as np

sys.path.insert(0, "box")
POOL = os.environ.get("POOL", "cut"); assert POOL in ("cut", "uniq", "orig")
_argv = sys.argv[1:]; assert _argv, __doc__
sys.argv = ["box1_gridA.py"]                                 # box1_gridA reads sys.argv only under __main__
import box1_gridA as GA                                      # noqa: E402

if POOL != "orig":
    T = GA.T; C4 = GA.C4
    hu = np.repeat(T["e_user"], np.diff(T["h_off"])).astype(np.int64); hi = T["h_item"].astype(np.int64); ht = T["h_ts"]
    sel = ht < C4
    if POOL == "cut":
        keep_ev = GA.ets < C4; keep_ev[np.unique(GA.r_ev[GA.vri])] = True
        sel &= keep_ev[np.repeat(np.arange(len(GA.ets)), np.diff(T["h_off"]))]
    cl = GA.pre & (GA.r_c == 1)
    cu = np.r_[hu[sel], GA.r_u[cl]]; ci = np.r_[hi[sel], GA.r_i[cl]]; ct = np.r_[ht[sel], GA.rt[cl]].astype(np.int64)
    n0 = len(GA.cu)
    k = np.unique(np.stack([cu, ci, ct], 1), axis=0)
    GA.cu, GA.ci, GA.ct = k[:, 0], k[:, 1], k[:, 2]
    # pool-dependent features (gridA.py:28,30,36,40,46), recomputed with the patched pool (rocchio() reads the module globals)
    u, i = GA.u, GA.i
    GA.F["taste_r25"] = (GA.rocchio(GA.V25)[u] * GA.V25[i]).sum(1)
    GA.F["taste_sph"] = (GA.rocchio(GA.Vs)[u] * GA.Vs[i]).sum(1)
    GA.F["u_lclk"] = np.log1p(np.bincount(GA.cu, minlength=GA.NU))[u]
    lastc = np.full(GA.NU, -1, np.int64); np.maximum.at(lastc, GA.cu, GA.ct)
    GA.F["u_hlastclk"] = np.where(lastc[u] > 0, np.log1p((GA.te - lastc[u]) / 3600), np.log1p(1000))
    warm = np.bincount(hu[T["h_ts"] < GA.T0], minlength=GA.NU).astype(float)
    GA.F["u_warm"] = (warm / np.maximum(np.bincount(GA.cu, minlength=GA.NU), 1))[u]
    for kk in ("taste_r25", "taste_sph", "u_lclk", "u_hlastclk", "u_warm"):
        GA.Fz[kk] = GA.zs(GA.F[kk])
    if "taste_avg" in GA.Fz:
        GA.Fz["taste_avg"] = GA.zs(GA.Fz["taste_r25"] + GA.Fz["taste_b14"] + GA.Fz["taste_sph"])
    print(f"[mia_cutpool_run] POOL={POOL}: box1_gridA pool {n0:,} -> {len(GA.cu):,} entries; taste_r25 / taste_sph / u_lclk / "
          f"u_hlastclk / u_warm recomputed", flush=True)
else:
    print("[mia_cutpool_run] POOL=orig: box1_gridA unchanged", flush=True)

sys.argv = _argv
runpy.run_path(_argv[0], run_name="__main__")
