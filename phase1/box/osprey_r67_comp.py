#!/usr/bin/env python3
"""osprey R67 step 1: val vs eval row composition (no labels). Val = the pool val rows (first events of users in [C4, C7), cut C4);
eval = eval.npz rows (first event of each user at/after C7, cut C7). Per row, as of that row's own cut:
  h_len (event history length), user pre-cut impressions (train rows of the user before the cut), candidate item clicks before the cut,
  hours since the cut, repeat (candidate in the event's own history). Prints shares per slice and the slice-level ratio p_eval / p_val.
"""
import numpy as np

C4, C7 = 1737676800, 1737936000; NU, NI = 54456, 50000
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
vri = Z["va_rowidx"]


def side(S, rows, cut, is_eval):
    r_ev = S["r_ev"][rows]; u = S["r_user"][rows].astype(np.int64); it = S["r_item"][rows].astype(np.int64)
    hl = np.diff(S["h_off"])[r_ev]; hrs = (S["e_ts"][r_ev] - cut) / 3600
    pre = T["e_ts"][T["r_ev"]] < cut
    uimp = np.bincount(T["r_user"][pre].astype(np.int64), minlength=NU)[u]
    hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
    hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
    ck = pre & (T["r_click"] == 1)
    key = np.unique(np.r_[hu[ht < cut] * NI + hi[ht < cut], T["r_user"][ck].astype(np.int64) * NI + T["r_item"][ck]])
    iclk = np.bincount(key % NI, minlength=NI)[it]
    ho = S["h_off"]; hkey = np.unique(np.repeat(np.arange(len(ho) - 1), np.diff(ho)).astype(np.int64) * NI + S["h_item"])
    rep = np.isin(r_ev.astype(np.int64) * NI + it, hkey)
    return dict(hl=hl, uimp=uimp, iclk=iclk, hrs=hrs, rep=rep)


V = side(T, vri, C4, False); Ev = side(E, np.arange(len(E["r_ev"])), C7, True)
SL = {"h_len": ("hl", [0, 1, 5, 21]), "user pre-cut imps": ("uimp", [0, 1, 31, 10 ** 9]), "item clicks < cut": ("iclk", [0, 1, 6, 21, 51, 10 ** 9]),
      "hours since cut": ("hrs", [0, 6, 24, 48, 72, 10 ** 9]), "repeat candidate": ("rep", [0, 1, 2])}
print(f"rows: val {len(vri):,} (events {len(vri) // 10:,}), eval {len(E['r_ev']):,} (events {len(E['r_ev']) // 10:,})")
for nm, (k, b) in SL.items():
    a, e = V[k].astype(float), Ev[k].astype(float)
    hv = np.histogram(a, b)[0] / len(a); he = np.histogram(e, b)[0] / len(e)
    lab = [f"{b[i]}-{b[i + 1] - 1 if b[i + 1] < 10 ** 8 else 'inf'}" for i in range(len(b) - 1)]
    print(f"\n{nm}:")
    for l, x, y in zip(lab, hv, he):
        print(f"  {l:>10s}  val {x:.4f}  eval {y:.4f}  ratio {y / max(x, 1e-9):.2f}")
print("R67_STEP1_DONE")
