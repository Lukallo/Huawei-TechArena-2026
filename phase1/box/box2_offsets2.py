#!/usr/bin/env python3
"""box2: offset arms with the between/within split (Marsellus 3 Nov 22:06). Base kept set; REF = base + 0.07 * fm_f24 (combo14b form).
NEW column z (standardised over val). Arms over REF:
  ADD    = REF + g * z
  MEAN   = REF + g * mean_e z                                 (constant per event: diagnostic D, share of ADD recovered)
  DEMEAN = REF + g * (z - mean_e z)                           (within-event only; between-event order can't move)
  SPLIT  = REF + gb * mean_e z + gw * (z - mean_e z)          (2-parameter split, grid both)
With F24=1 the NEW column is fm_f24 itself and REF = base (no offset), to read f24's own split.
Honest: house halves (gate.py rng), Caruana-48 refit per train half, g's picked on the train half (grids clipped to [0, 0.14]),
scored on the test half vs REF. Gate: 1000 event-bootstrap resamples of val (full-val refit, median fold g's):
DEMEAN keep if honest mean >= +0.000015, P(delta>0) >= 0.80, p10 > 0; others P >= 0.85 and p10 > 0. A SPLIT component whose
own bootstrap P(component helps) < 0.85 is reported as 'zero it'.
usage: [F24=1] python box/box2_offsets2.py kept.json NEW_va.npy
"""
import importlib.util, json, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

kp, newp = sys.argv[1], sys.argv[2]; SELF = os.environ.get("F24") == "1"
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "../fm2/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
F = np.load("/home/dcvetkovic/work/perftest/combo_in/fm_f24_va.npy").astype(np.float64).ravel()
z = np.load(newp).astype(np.float64).ravel(); z = (z - z.mean()) / z.std()
y = G.y.astype(int); N = len(y); E = N // 10
zb = np.repeat(z.reshape(E, 10).mean(1), 10); zw = z - zb
G.kept = json.load(open(kp)); Sv = G.pool("va"); X = np.column_stack([Sv[n][0] for n in Sv]).astype(np.float64)
print(f"base {os.path.basename(kp)}; NEW {os.path.basename(newp)}; REF = base{'' if SELF else ' + 0.07 f24'}; "
      f"corr(NEW, f24) {np.corrcoef(z, F)[0, 1]:.3f}; between-share var {zb.var() / z.var():.3f}", flush=True)


def wblend(Xm, w):
    acc = np.zeros(len(Xm), np.float64)
    for j in range(Xm.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))


def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt


XTRA = 0.0
for one in [x for x in os.environ.get("EXTRA", "").split(",") if x]:   # EXTRA='va.npy:g,...': further fixed offsets in REF (e.g. 0.02 R102)
    pth, gg = one.rsplit(":", 1); XTRA = XTRA + float(gg) * np.load(pth).astype(np.float64).ravel()
ref_of = lambda w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J + (0.0 if SELF else 0.07 * F) + XTRA
GR = np.round(np.arange(0, 0.141, 0.01), 3)
rng = np.random.default_rng(0); splits = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
res = {"ADD": [], "MEAN": [], "DEMEAN": [], "SPLIT": []}; gs = {"ADD": [], "MEAN": [], "DEMEAN": [], "SPLIT": []}
for tr in splits:
    te = ~tr; r = ref_of(caruana(X[tr], y[tr])); a_ref = AUC(y[te], r[te])
    g = max(GR, key=lambda g: AUC(y[tr], (r + g * z)[tr])); gs["ADD"].append(g); res["ADD"].append(AUC(y[te], (r + g * z)[te]) - a_ref)
    g = max(GR, key=lambda g: AUC(y[tr], (r + g * zb)[tr])); gs["MEAN"].append(g); res["MEAN"].append(AUC(y[te], (r + g * zb)[te]) - a_ref)
    g = max(GR, key=lambda g: AUC(y[tr], (r + g * zw)[tr])); gs["DEMEAN"].append(g); res["DEMEAN"].append(AUC(y[te], (r + g * zw)[te]) - a_ref)
    gb, gw = 0.07, 0.0
    for _ in range(2):   # coordinate ascent on the 2-parameter split
        gb = max(GR, key=lambda v: AUC(y[tr], (r + v * zb + gw * zw)[tr]))
        gw = max(GR, key=lambda v: AUC(y[tr], (r + gb * zb + v * zw)[tr]))
    gs["SPLIT"].append((gb, gw)); res["SPLIT"].append(AUC(y[te], (r + gb * zb + gw * zw)[te]) - a_ref)
rf = ref_of(caruana(X, y)); evs = np.arange(E); rb = np.random.default_rng(1)
idx = [(e[:, None] * 10 + np.arange(10)).ravel() for e in (rb.choice(evs, E) for _ in range(1000))]
boot = lambda s, base: np.array([AUC(y[i], s[i]) - AUC(y[i], base[i]) for i in idx])
for a in ("ADD", "MEAN", "DEMEAN", "SPLIT"):
    d = np.array(res[a])
    if a == "SPLIT":
        gb = float(np.median([p[0] for p in gs[a]])); gw = float(np.median([p[1] for p in gs[a]]))
        s = rf + gb * zb + gw * zw; bs = boot(s, rf)
        pb = (boot(rf + gb * zb + gw * zw, rf + gw * zw) > 0).mean(); pw = (boot(rf + gb * zb + gw * zw, rf + gb * zb) > 0).mean()
        gtxt = f"g_between {[p[0] for p in gs[a]]} -> {gb}, g_within {[p[1] for p in gs[a]]} -> {gw}; component P(helps): between {pb:.2f}{' (zero it)' if pb < .85 else ''}, within {pw:.2f}{' (zero it)' if pw < .85 else ''}"
    else:
        gm = float(np.median(gs[a])); s = rf + gm * {"ADD": z, "MEAN": zb, "DEMEAN": zw}[a]; bs = boot(s, rf); gtxt = f"g {gs[a]} -> median {gm}"
    p, q = (bs > 0).mean(), np.percentile(bs, 10)
    ok = (d.mean() >= 1.5e-5 and p >= .80 and q > 0) if a == "DEMEAN" else (d.mean() > 0 and (d > 0).all() and p >= .85 and q > 0)
    if a == "MEAN":
        add = np.array(res["ADD"]).mean(); print(f"  (D) event-mean share of the ADD gain: {d.mean() / add if add else float('nan'):.2f}", flush=True)
    print(f"{a:6s} vs REF: honest {d.mean():+.6f} folds {np.round(d * 1e5).astype(int).tolist()}e-5 ({int((d > 0).sum())}/4); {gtxt}; "
          f"bootstrap P(>0) {p:.2f}, p10 {q:+.6f}{'  KEEP' if ok else ''}", flush=True)
