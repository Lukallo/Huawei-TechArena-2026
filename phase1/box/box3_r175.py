#!/usr/bin/env python3
"""R175 SUBTRACT lane, box3's second read (Marsellus 13:05, vincent's 13:06 pre-registered arms).
Base = P5's val side (zero-test build == box2_PROBE_P5) = probit(rank(blend)) + R + 0.105 J + OFF_P5, with
OFF_P5 = 0.07 f24 + 0.02 R102 + 0.147 r95m + 0.059 r95d + 0.034 W6b. r95m / r95d are recovered from P5's r95 offset column
(r95off = 0.147 m + 0.059 (z - m); its event mean is 0.147 m, its within part 0.059 (z - m)), asserted to rebuild OFF_P5.
10 arms = {f24, R102, r95m, r95d, W6b} x {REMOVE (g -> 0), HALF (g -> g / 2)}; every other term fixed; NO refit (no selection).
Reads, on ALL C4 val events (no halves needed: nothing is fit): standard AUC delta and delay-weighted AUC delta
(vincent_delayw_va 0cdf0336), each with a 1000-event (weighted) bootstrap P(delta > 0). The d6 leg is vincent's.
  python box/box3_r175.py
"""
import hashlib, importlib.util, sys
import numpy as np
from sklearn.metrics import roc_auc_score as AUC
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
ld = lambda p: np.load(p).astype(np.float64).ravel()
y = G.y.astype(int); N = len(y); E = N // 10
P5 = ld("box/work/autob/zerotest/out/zerotest_va.npy")
OFF = ld("box/work/box3/probe_p5/off_va.npy"); r95 = ld("box/work/box3/probe_p4/r95off_va.npy")
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
r95m = em(r95) / 0.147; r95d = (r95 - em(r95)) / 0.059
comp = {"f24": (ld("box/work/box3/c13in/fm_f24_va.npy"), 0.07), "R102": (ld("box/work/r102/r102_va.npy"), 0.02),
        "r95m": (r95m, 0.147), "r95d": (r95d, 0.059), "W6b": (ld("box/work/w6b/wolf_w6b_va.npy"), 0.034)}
rebuilt = sum(g * v for v, g in comp.values())
print(f"OFF_P5 rebuilt from the 5 parts: max |d| {np.abs(rebuilt - OFF).max():.2e}", flush=True); assert np.abs(rebuilt - OFF).max() < 1e-6
DW = "box/work/r170/vincent_delayw_va.npy"; assert md5(DW) == "0cdf0336"; w = np.load(DW).astype(np.float64)
a0, a0w = AUC(y, P5), AUC(y, P5, sample_weight=w)
rb = np.random.default_rng(1); boots = [rb.integers(0, E, E) for _ in range(1000)]
def boot(arm, wt):
    out = []
    for e in boots:
        i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = {} if wt is None else {"sample_weight": wt[i]}
        out.append(AUC(y[i], arm[i], **kw) - AUC(y[i], P5[i], **kw))
    return (np.array(out) > 0).mean()
import multiprocessing as mp
ARMS = [(k, tag, f) for k in comp for tag, f in (("REMOVE", 1.0), ("HALF", 0.5))]
def job(a):
    k, tag, f = a; v, g = comp[k]; arm = P5 - f * g * v
    return a, AUC(y, arm) - a0, boot(arm, None), AUC(y, arm, sample_weight=w) - a0w, boot(arm, w)
with mp.get_context("fork").Pool(len(ARMS)) as Pp: res = Pp.map(job, ARMS)
print(f"{'arm':14s} {'std val delta':>14s} {'P':>6s} {'delay-wtd delta':>16s} {'P':>6s}", flush=True)
for (k, tag, f), d, p, dw, pw in res: print(f"{k + ' ' + tag:14s} {d:+14.7f} {p:6.3f} {dw:+16.7f} {pw:6.3f}", flush=True)
