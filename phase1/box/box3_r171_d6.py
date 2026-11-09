#!/usr/bin/env python3
"""R171 = R170's pre-registered DAY-6 leg (Marsellus 11:29), box3. Declared before any read:
  weights: R170's arm-W counts fit on ALL C3 + ALL C4 (box/work/r170/r170_final_weights.json, from box3_r170_gate.py FINAL=1)
           vs P5's shipped counts (= the control fit on all C4; REPRO-identical).
  members: each member's C6 rebuild at box/work/r171/d6/<name>_d6_va.npy, one score per row of box5_d6_rows (dec258b6),
           ranked within d6. A member with NO C6 file is dropped from BOTH arms' d6 blend (weights renormalised over the
           members present), and the list is printed.
  score  : probit(rank(blend)) + P5's d6 offsets at their shipped g (f24 0.07, R102 0.02, W6b 0.034; r95 only if box5 posts its
           d6 column already in P5's offset form box5_r95off_d6.npy, else omitted)
           — identical in both arms, so they only set the base the blends compete on; R / J have no d6 build (not used).
  test   : AUC(R170) − AUC(P5) on the d6 events NOT in the C4 val pool (Marsellus 11:31; full d6 = record only);
           1000-event bootstrap over those events; PASS = delta > 0 AND P >= 0.85.
  python box/box3_r171_d6.py
"""
import hashlib, json, os
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
D6R = os.environ.get("D6ROWS", "box/work/r170/box5_d6_rows.npy"); assert md5(D6R) == "dec258b6"
rows = np.load(D6R).astype(np.int64); T = np.load("data/train.npz"); y = T["r_click"][rows].astype(int); N = len(y); E = N // 10
C6, C7 = 1737331200 + 6 * 86400, 1737331200 + 7 * 86400; _ts = T["e_ts"][T["r_ev"][rows]]
assert ((_ts >= C6) & (_ts < C7)).all(), "d6 rows outside [C6, C7)"   # hattori 11:48
F = json.load(open("box/work/r170/r170_final_weights.json")); names = F["names"]
MAN = {e["name"]: e for e in json.load(open("box/work/r170/manifest.json"))["members"]}
wP5, wW = np.array(F["w_p5_control_all_c4"]), np.array(F["w_r170_W"])
cols, have = [], []
for j, n in enumerate(names):
    p = f"box/work/r171/d6/{n}_d6_va.npy"
    want = MAN.get(n, {}).get("d6_md5")
    if os.path.exists(p):
        assert want and md5(p) == want, f"{n}: d6 file not in manifest or md5 != cleared value"   # mia 11:30 (1)
        v = np.load(p).astype(np.float64).ravel(); assert len(v) == N and np.isfinite(v).all(), n
        cols.append(rankdata(v) / N); have.append(j)
missing = [names[j] for j in range(len(names)) if j not in have]
print(f"d6 members present {len(have)} / {len(names)}; dropped from BOTH arms: {missing}", flush=True)
drop = [j for j in range(len(names)) if j not in have]
print(f"dropped weight share: P5 arm {wP5[drop].sum() / wP5.sum():.3f}, R170 arm {wW[drop].sum() / wW.sum():.3f} (mia 11:30 (3))", flush=True)
X = np.column_stack(cols)
def blend(w):
    ww = w[have]; return (X * ww).sum(1) / ww.sum()
OFFS = {"f24": ("box/work/r170/d6off/magpie_d6_f24.npy", 0.07), "r102": ("box/work/r170/d6off/magpie_d6_r102.npy", 0.02),
        "w6b": ("box/work/r170/d6off/wolf_w6b_d6.npy", 0.034),
        "r95": ("box/work/r170/d6off/box5_r95off_d6.npy", 1.0)}   # only if box5 posts r95 already in P5's offset form (0.147·m + 0.059·(z−m)); else omitted
off = np.zeros(N)
for k, (p, g) in OFFS.items():
    if os.path.exists(p):
        if k == "r95": assert md5(p) == "f7b82c80", "r95 d6 offset != the declared build"   # box3 13:3x: from box5_r95clogit_c6_va 6cf4c9a6 (mia 11:53) by the recipe that rebuilds P5's r95off_va to 5.6e-17
        v = np.load(p).astype(np.float64).ravel(); assert len(v) == N, k; off += g * v; print(f"offset {k} g {g} ({md5(p)})", flush=True)
    else: print(f"offset {k}: no d6 file, omitted (both arms)", flush=True)
sP5 = norm.ppf(rankdata(blend(wP5)) / (N + 1)) + off; sW = norm.ppf(rankdata(blend(wW)) / (N + 1)) + off
# Marsellus 11:31 (mia 11:28), fixed before any read: PRIMARY = d6 events NOT in the C4 val pool (users whose first event after C4
# falls on day 6 were already scored at C4); the full-d6 number is record only.
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; c4ev = np.unique(T["r_ev"][vri])
ev_d6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev_d6, c4ev)
print(f"d6 events {E}; in the C4 pool {int((~fresh).sum())}; fresh {int(fresh.sum())} ({fresh.mean():.3f})", flush=True)
assert int(fresh.sum()) == 31165, f"fresh d6 events {int(fresh.sum())} != 31,165 (fixed before any read; oldboy 11:49)"
def leg(evmask, tag):
    ev = np.flatnonzero(evmask); i0 = (ev[:, None] * 10 + np.arange(10)).ravel()
    d = AUC(y[i0], sW[i0]) - AUC(y[i0], sP5[i0])
    rb = np.random.default_rng(1); bs = []
    for _ in range(1000):
        e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[i], sW[i]) - AUC(y[i], sP5[i]))
    bs = np.array(bs); p = (bs > 0).mean()
    print(f"R171 d6 [{tag}]: AUC P5-weights {AUC(y[i0], sP5[i0]):.6f}  R170-weights {AUC(y[i0], sW[i0]):.6f}  delta {d:+.7f}  boot P {p:.3f}"
          f" p10 {np.percentile(bs, 10):+.7f}" + (("  PASS" if d > 0 and p >= 0.85 else "  FAIL") if tag == "PRIMARY fresh" else "  (record only)"), flush=True)
leg(fresh, "PRIMARY fresh"); leg(np.ones(E, bool), "full d6")
