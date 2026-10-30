#!/usr/bin/env python3
"""Q19 step 1: calibrate the within-group tilt kappa at the VAL_DAY=4 cutoff.
Compares mean exposure cos (e_u . f_i) and the within-group shift e_u . (f_i - m_g) of
  real logged pre-cutoff slates (shown items, clicked items), warm-up clicks,
  popularity companions (production), and group companions for kappa in a grid.
  python r5l_q19_calib.py
"""
import ctypes
import ctypes.wintypes as wt
import time

import numpy as np

from r5l_q19_sampler import expo_setup, draw_companions, within_shift

DAY, T0 = 86400, 1737331200; NU, NI = 54456, 50000
t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:5.0f}s]", *x, flush=True)


def peak_gb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t)] + [(f"x{i}", ctypes.c_size_t) for i in range(6)]
    p = PMC(); p.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(p), p.cb)
    return p.PeakWorkingSetSize / 1e9


c = T0 + 4 * DAY
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
S = expo_setup(T, E, c)
say(f"setup done; groups {np.bincount(S['lab'][S['lab'] >= 0], minlength=20).tolist()}, unassigned mass {S['p_un']:.4f}, peak {peak_gb():.2f} GB")
rng = np.random.default_rng(0)
# warm-up clicks (before T0) from the history columns, deduped per (user, item)
hev = np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))
mw = T["h_ts"] < T0
wk = np.unique(T["e_user"][hev[mw]].astype(np.int64) * NI + T["h_item"][mw]); del hev
wu, wi = wk // NI, wk % NI
sel = rng.choice(len(wu), 200000, replace=False); wu, wi = wu[sel], wi[sel]
ok = S["nimp_u"][wu] >= 30; wu, wi = wu[ok], wi[ok]
say(f"warm-up clicks sampled {len(wu):,} (users with >= 30 pre-cutoff impressions)")
# real logged pre-cutoff slates of the same kind of users
Iu, Ii = S["Iu"], S["Ii"]
r_ts = T["e_ts"][T["r_ev"]]; m = r_ts < c; Iy = T["r_click"][m] == 1
pick = rng.choice(np.flatnonzero(S["nimp_u"][Iu] >= 30), 400000, replace=False)
ws, cs_ = within_shift(S, Iu[pick], Ii[pick][:, None])
pc = rng.choice(np.flatnonzero(Iy & (S["nimp_u"][Iu] >= 30)), 200000, replace=False)
wc, cc = within_shift(S, Iu[pc], Ii[pc][:, None])
print(f"real shown items:   cos {cs_:+.4f}  within-group shift {ws:+.4f}")
print(f"real clicked items: cos {cc:+.4f}  within-group shift {wc:+.4f}")
w0, c0 = within_shift(S, wu, wi[:, None])
print(f"warm-up clicks:     cos {c0:+.4f}  within-group shift {w0:+.4f}")
Cp = rng.choice(NI, size=(len(wu), 9), p=S["w"] / S["w"].sum())
w1, c1 = within_shift(S, wu, Cp)
print(f"popularity companions (production): cos {c1:+.4f}  within-group shift {w1:+.4f}")
for kappa in (0, 2, 4, 6, 8):
    Cg = draw_companions(S, wu, kappa, rng)
    w2, c2 = within_shift(S, wu, Cg)
    print(f"group companions kappa={kappa}: cos {c2:+.4f}  within-group shift {w2:+.4f}  "
          f"(click - companion gap {c0 - c2:+.4f}; real slates {cc - cs_:+.4f})", flush=True)
say(f"done, peak {peak_gb():.2f} GB")
