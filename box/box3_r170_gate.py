#!/usr/bin/env python3
"""R170 TWO-ORIGIN BLEND WEIGHTS gate (box3 harness; hattori's pre-registration 09:59 + mia 10:01, fixed before any C3 file).
Fixed: P5's member set (pool 10 + kept 19), Caruana-48, BAG 16, the post form probit(rank(blend)) + R + 0.105 J + OFF_P5.
Only the blend weights change (arm W; P5's g's kept). Per C4 house half h (gate.py data, default_rng(HSEED), 2 reps x 2 halves):
  CONTROL = BAG-16 Caruana-48 on the C4 TRAIN half only (each bag round = a random half of it), objective AUC_C4.
  ARM W   = BAG-16 Caruana-48, each round = random half of C3 ∪ random half of the C4 train half,
            objective = 0.5 AUC_C3(round) + 0.5 AUC_C4(round): AUCs computed WITHIN each origin (no cross-origin pairs,
            not event-weighted); every member column is rank-normalised SEPARATELY per origin.
  Both arms' bag-mean counts -> blend over all C4 val rows -> post form; delta (W - control) on the C4 TEST half.
PASS (hattori): confirm mean > 0, both confirm halves >= 0, per-half bootstrap P >= 0.85, select mean >= -0.00001.
C3 inputs: box/work/r170/c3/<member>_c3_va.npy, one score per row of box3_c3_rows (a75a00e6); labels box3_c3_y (69228ea1).
Warning (hattori): Spearman of the members' standalone AUC ranks, C3 vs C4, < 0.8.
  HSEED=0 python box/box3_r170_gate.py          (REQUIRE_ALL=1 default: refuses to run with a member missing at C3)
"""
import hashlib, importlib.util, json, multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score as AUC

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy").astype(np.float64); J = np.load(f"{A2}/j14cen_va.npy").astype(np.float64)
OFF = np.load("box/work/box3/probe_p5/off_va.npy").astype(np.float64).ravel()
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
W3 = "box/work/r170"
assert md5(f"{W3}/box3_c3_rows.npy") == "a75a00e6" and md5(f"{W3}/box3_c3_y.npy") == "69228ea1"
R3 = np.load(f"{W3}/box3_c3_rows.npy"); Y3 = np.load(f"{W3}/box3_c3_y.npy").astype(int)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); assert len(np.intersect1d(R3, Z["va_rowidx"])) == 0, "C3 rows overlap C4 val"
y4 = G.y.astype(int); N4 = len(y4); E4 = N4 // 10; N3 = len(Y3); E3 = N3 // 10
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); S4 = G.pool("va"); names = list(S4)
X4 = np.column_stack([S4[n][0] for n in names]).astype(np.float64)        # already rank-normalised on C4 (gate.py nrm)
SMOKE = os.environ.get("SMOKE") == "1"                                   # code check only: stand-in C3 = first C4 events (numbers meaningless)
if SMOKE:
    E3 = 30000; N3 = E3 * 10; Y3 = y4[:N3].copy(); X3s = X4[:N3]
have = {n: f"{W3}/c3/{n}_c3_va.npy" for n in names if os.path.exists(f"{W3}/c3/{n}_c3_va.npy")} if not SMOKE else {n: None for n in names}
miss = [n for n in names if n not in have]
print(f"C3 members present {len(have)} / {len(names)}; missing: {miss}", flush=True)
if miss and os.environ.get("REQUIRE_ALL", "1") == "1": sys.exit("REQUIRE_ALL: not every member exists at C3")
if SMOKE and os.environ.get("SMOKE_HELD"):
    for n in os.environ["SMOKE_HELD"].split(","): have.pop(n, None)
HELD = [j for j, n in enumerate(names) if n not in have]   # declared fallback: C4 weight held (count from the same bag's control fit)
AV = [j for j in range(len(names)) if j not in HELD]
print(f"HELD at C4 weights: {[names[j] for j in HELD]}", flush=True)
for n in names:
    if n not in have and not SMOKE: have[n] = None
X3 = (np.column_stack([rankdata(X3s[:, j]) / N3 for j in range(len(names))]) if SMOKE else
      np.column_stack([rankdata(np.load(have[n]).astype(np.float64).ravel()) / N3 if have[n] else np.zeros(N3) for n in names]))   # ranked within C3; held = unused zeros
assert X3.shape[0] == N3
a3 = np.array([AUC(Y3, X3[:, j]) if j in AV else np.nan for j in range(len(names))]); a4 = np.array([AUC(y4, X4[:, j]) for j in range(len(names))])
rho = spearmanr(a3[AV], a4[AV]).correlation
print(f"standalone AUC rank Spearman C3 vs C4 = {rho:.3f}{'  WARNING (< 0.8): C3 favours some families' if rho < 0.8 else ''}", flush=True)
for n, x, z in sorted(zip(names, a3, a4), key=lambda t: -t[2]): print(f"  {n:24s} C4 {z:.5f}  C3 {x:.5f}", flush=True)

def wblend(X, w): return sum(float(w[j]) * X[:, j] for j in range(X.shape[1]) if w[j]) / float(np.sum(w))
def caruana(parts, steps=48):
    """parts = [(X, y, weight)]: greedy on sum_k weight_k * AUC(y_k, blend_k)."""
    cnt = np.zeros(parts[0][0].shape[1]); cur = [np.zeros(len(p[1])) for p in parts]
    for t in range(steps):
        def obj(j): return sum(wt * AUC(yy, (c * t + X[:, j]) / (t + 1)) for (X, yy, wt), c in zip(parts, cur))
        j = max(range(len(cnt)), key=obj); cnt[j] += 1
        cur = [(c * t + X[:, j]) / (t + 1) for (X, _, _), c in zip(parts, cur)]
    return cnt
def caruana_held(X3s, y3s, X4s, y4s, held_cnt, steps=48):
    """arm W under the fallback: held members' counts fixed (from the same bag's control fit); the remaining
    steps chosen among available members on 0.5 AUC_C3(available-only blend) + 0.5 AUC_C4(full blend)."""
    cnt = held_cnt.astype(float).copy(); t4 = int(cnt.sum())
    cur4 = (X4s[:, HELD] @ cnt[HELD] / t4) if t4 else np.zeros(len(y4s)); cur3 = np.zeros(len(y3s)); t3 = 0
    for _ in range(steps - t4):
        def obj(j): return 0.5 * AUC(y3s, (cur3 * t3 + X3s[:, j]) / (t3 + 1)) + 0.5 * AUC(y4s, (cur4 * t4 + X4s[:, j]) / (t4 + 1))
        j = max(AV, key=obj); cnt[j] += 1
        cur3 = (cur3 * t3 + X3s[:, j]) / (t3 + 1); cur4 = (cur4 * t4 + X4s[:, j]) / (t4 + 1); t3 += 1; t4 += 1
    return cnt
def evrows(mask_ev): return (np.flatnonzero(mask_ev)[:, None] * 10 + np.arange(10)).ravel()
if os.environ.get("REPRO") == "1":   # mia / hattori: the CONTROL procedure on ALL C4 must reproduce P5's shipped Caruana counts
    evr = np.arange(E4)
    def _bag(b):
        r = np.random.default_rng(1000 + b).random(E4) < 0.5          # = box3_build_va_p4.py's bag draws
        return caruana([(X4[evrows(r)], y4[evrows(r)], 1.0)])
    with mp.get_context("fork").Pool(16) as P: ws = P.map(_bag, range(16))
    w = np.mean(ws, 0); ship = json.load(open("box/work/autob/zerotest/out/meta.json"))["zerotest"]["weights"]
    diff = max(abs(float(w[j]) - ship.get(n, 0.0)) for j, n in enumerate(names))
    print(f"REPRO control-on-all-C4 vs P5 shipped weights: max |count diff| = {diff:.4f}  {'IDENTICAL' if diff < 1e-9 else 'DIFFERS'}", flush=True)
    # wolf 11:00 gap: the post form with the shipped weights must reproduce P5's shipped val side (catches a wrong OFF / R / J file)
    wsh = np.array([ship.get(n, 0.0) for n in names])
    p5hat = norm.ppf(rankdata(wblend(X4, wsh)) / (N4 + 1)) + R + 0.105 * J + OFF
    p5 = np.load("box/work/autob/zerotest/out/zerotest_va.npy").astype(np.float64)   # = box2_PROBE_P5's val side (zero test, byte-identical CSV)
    dd = float(np.abs(p5hat - p5).max()); nr = int((np.abs(p5hat - p5) > 1e-9).sum())
    rk = np.abs(np.round(norm.cdf(p5 - (R + 0.105 * J + OFF)) * (N4 + 1)) - rankdata(wblend(X4, wsh))).max()   # summation order can swap near-tied ranks
    a_hat, a_p5 = AUC(y4, p5hat), AUC(y4, p5)
    ok = rk <= 1 and abs(a_hat - a_p5) < 1e-9
    print(f"REPRO post(shipped weights) vs P5 shipped val side: {nr} rows differ, max |d| {dd:.2e}, max |rank diff| {rk:.0f}, AUC {a_hat:.9f} vs {a_p5:.9f}  {'OK (tie order only)' if ok else 'MISMATCH'}", flush=True)
    sys.exit(0)
rng = np.random.default_rng(int(os.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = rng.random(E4) < 0.5; halves += [h, ~h]
NB = int(os.environ.get("BAG", 16))
def fit(args):
    h, arm, b = args; tr_ev = halves[h]
    r = np.random.default_rng(10_000 * h + b)
    sub4 = tr_ev & (r.random(E4) < 0.5); i4 = evrows(sub4)
    if arm == "control": return args, caruana([(X4[i4], y4[i4], 1.0)])
    sub3 = r.random(E3) < 0.5; i3 = evrows(sub3)
    if not HELD: return args, caruana([(X3[i3], Y3[i3], 0.5), (X4[i4], y4[i4], 0.5)])
    ctl = caruana([(X4[i4], y4[i4], 1.0)]); held_cnt = np.zeros(len(names)); held_cnt[HELD] = ctl[HELD]   # same bag sub-sample as control
    return args, caruana_held(X3[i3], Y3[i3], X4[i4], y4[i4], held_cnt)
jobs = [(h, a, b) for h in range(4) for a in ("control", "W") for b in range(NB)]
with mp.get_context("fork").Pool(int(os.environ.get("NP", 48))) as P: out = dict(P.map(fit, jobs, chunksize=1))
post = lambda w: norm.ppf(rankdata(wblend(X4, w)) / (N4 + 1)) + R + 0.105 * J + OFF
S, d = {}, []
for h in range(4):
    for a in ("control", "W"): S[(h, a)] = post(np.mean([out[(h, a, b)] for b in range(NB)], 0))
    te = evrows(~halves[h]); d.append(AUC(y4[te], S[(h, "W")][te]) - AUC(y4[te], S[(h, "control")][te]))
rb = np.random.default_rng(1); bs = []
for _ in range(1000):
    tot = 0.0
    for h in (2, 3):
        e = np.flatnonzero(~halves[h]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()   # resample = that half's own size
        tot += AUC(y4[i], S[(h, "W")][i]) - AUC(y4[i], S[(h, "control")][i])
    bs.append(tot / 2)
bs = np.array(bs); p, q = (bs > 0).mean(), np.percentile(bs, 10)
win = np.mean(d[2:]) > 0 and d[2] >= 0 and d[3] >= 0 and p >= 0.85 and np.mean(d[:2]) >= -0.00001
wc = {n: round(float(np.mean([out[(h, 'control', b)][j] for h in range(4) for b in range(NB)])), 2) for j, n in enumerate(names)}
ww = {n: round(float(np.mean([out[(h, 'W', b)][j] for h in range(4) for b in range(NB)])), 2) for j, n in enumerate(names)}
print("mean counts control:", {k: v for k, v in wc.items() if v}, flush=True); print("mean counts W      :", {k: v for k, v in ww.items() if v}, flush=True)
if os.environ.get("FINAL") == "1":   # R171 d6 leg: the weights R170 would ship = BAG-16 arm W on ALL C3 + ALL C4 (held at the all-C4 control count)
    def _fin(b):
        r = np.random.default_rng(1000 + b); s4 = r.random(E4) < 0.5; i4 = evrows(s4); s3 = r.random(E3) < 0.5; i3 = evrows(s3)
        ctl = caruana([(X4[i4], y4[i4], 1.0)])
        if not HELD: return ctl, caruana([(X3[i3], Y3[i3], 0.5), (X4[i4], y4[i4], 0.5)])
        hc = np.zeros(len(names)); hc[HELD] = ctl[HELD]; return ctl, caruana_held(X3[i3], Y3[i3], X4[i4], y4[i4], hc)
    with mp.get_context("fork").Pool(16) as P: fo = P.map(_fin, range(16))
    wP5 = np.mean([a for a, _ in fo], 0); wW = np.mean([b for _, b in fo], 0)
    json.dump({"names": names, "held": [names[j] for j in HELD], "w_p5_control_all_c4": wP5.tolist(), "w_r170_W": wW.tolist()}, open(f"{W3}/r170_final_weights.json", "w"), indent=1)
    print("FINAL weights written: box/work/r170/r170_final_weights.json (control-on-all-C4 == P5's shipped counts by REPRO)", flush=True)
# DELAY-WEIGHTED val leg (Marsellus 12:33 / mia 12:32, declared before any read): the same arms and halves, AUC weighted by
# vincent_delayw_va (0cdf0336, mia-PASS; == box3's 057d24d9 to 1e-7; val events reweighted to eval's hours-since-cut mix); per-half weighted bootstrap (events resampled
# with their weights); PASS = the same four conditions as the standard leg, on the weighted read.
DW = "box/work/r170/vincent_delayw_va.npy"; assert hashlib.md5(open(DW, "rb").read()).hexdigest()[:8] == "0cdf0336"; wv = np.load(DW).astype(np.float64)   # Marsellus 12:39: the shared file (== box3_delay_w_va 057d24d9 to 1e-7)
dw = [AUC(y4[evrows(~halves[h])], S[(h, "W")][evrows(~halves[h])], sample_weight=wv[evrows(~halves[h])])
      - AUC(y4[evrows(~halves[h])], S[(h, "control")][evrows(~halves[h])], sample_weight=wv[evrows(~halves[h])]) for h in range(4)]
rbw = np.random.default_rng(2); bw = []
for _ in range(1000):
    tot = 0.0
    for h in (2, 3):
        e = np.flatnonzero(~halves[h]); e = rbw.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
        tot += AUC(y4[i], S[(h, "W")][i], sample_weight=wv[i]) - AUC(y4[i], S[(h, "control")][i], sample_weight=wv[i])
    bw.append(tot / 2)
bw = np.array(bw); pw = (bw > 0).mean()
winw = np.mean(dw[2:]) > 0 and dw[2] >= 0 and dw[3] >= 0 and pw >= 0.85 and np.mean(dw[:2]) >= -0.00001
print(f"R170 DELAY-WEIGHTED seed {os.environ.get('HSEED', 0)}: select [{dw[0]*1e6:+.1f} {dw[1]*1e6:+.1f}] confirm [{dw[2]*1e6:+.1f} {dw[3]*1e6:+.1f}]e-6 "
      f"confirm mean {np.mean(dw[2:]):+.7f}; weighted P {pw:.3f} p10 {np.percentile(bw, 10):+.7f}{'  PASS' if winw else '  FAIL'}", flush=True)
# ACTIVITY-weighted leg (Marsellus 12:39 (c)): butch's label-free file, md5 given in env ACTW_MD5; same rule as the delay leg
if os.environ.get("ACTW"):
    AW = os.environ["ACTW"]; _am = hashlib.md5(open(AW, "rb").read()).hexdigest()[:8]; assert _am == os.environ["ACTW_MD5"]
    ACT_FAILED = {"6ee551fa", "cc60c879"}            # butch's unmatched-window files, FAILED by mia 12:46 (mia 12:52 guard)
    ACT_CLEARED = set(os.environ.get("ACTW_CLEARED", "").split(",")) - {""}   # md5s mia has cleared, passed explicitly
    assert _am not in ACT_FAILED, f"activity file {_am} FAILED the matched-window audit"; assert _am in ACT_CLEARED, f"activity file {_am} not in the cleared list"
    wa = np.load(AW).astype(np.float64); assert len(wa) == N4
    da = [AUC(y4[evrows(~halves[h])], S[(h, "W")][evrows(~halves[h])], sample_weight=wa[evrows(~halves[h])])
          - AUC(y4[evrows(~halves[h])], S[(h, "control")][evrows(~halves[h])], sample_weight=wa[evrows(~halves[h])]) for h in range(4)]
    rba = np.random.default_rng(3); ba = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero(~halves[h]); e = rba.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            tot += AUC(y4[i], S[(h, "W")][i], sample_weight=wa[i]) - AUC(y4[i], S[(h, "control")][i], sample_weight=wa[i])
        ba.append(tot / 2)
    ba = np.array(ba); pa = (ba > 0).mean(); wina = np.mean(da[2:]) > 0 and da[2] >= 0 and da[3] >= 0 and pa >= 0.85 and np.mean(da[:2]) >= -0.00001
    print(f"R170 ACTIVITY-WEIGHTED seed {os.environ.get('HSEED', 0)}: confirm [{da[2]*1e6:+.1f} {da[3]*1e6:+.1f}]e-6 mean {np.mean(da[2:]):+.7f}; weighted P {pa:.3f}{'  PASS' if wina else '  FAIL'}", flush=True)
# per val delay day (mia 12:41): confirm-half delta by day 0 / 1 / 2 since C4, a count-weighted line, extrapolated to eval's day mix (incl. 3-6 d)
_T = np.load("data/train.npz"); _ev = _T["r_ev"][Z["va_rowidx"]][::10]; dday = ((_T["e_ts"][_ev] - (1737331200 + 4 * 86400)) // 86400).astype(int)
_E = np.load("data/eval.npz"); eday = np.minimum((_E["e_ts"] - (1737331200 + 7 * 86400)) // 86400, 6).astype(int); emix = np.bincount(eday, minlength=7) / len(eday)
per, cnt = [], []
for k in range(3):
    dd = []
    for h in (2, 3):
        ev = np.flatnonzero((~halves[h]) & (dday == k)); i = evrows(np.isin(np.arange(E4), ev))
        dd.append(AUC(y4[i], S[(h, "W")][i]) - AUC(y4[i], S[(h, "control")][i]))
    per.append(np.mean(dd)); cnt.append(int((dday == k).sum()))
cf = np.polyfit(np.arange(3), per, 1, w=np.sqrt(cnt)); extrap = float(sum(emix[k] * (cf[0] * k + cf[1]) for k in range(7)))
print(f"R170 per-delay-day (confirm halves): d0 {per[0]*1e6:+.1f} d1 {per[1]*1e6:+.1f} d2 {per[2]*1e6:+.1f}e-6 (events {cnt}); slope {cf[0]*1e6:+.1f}e-6/day; "
      f"extrapolated to eval's day mix {emix.round(3).tolist()}: {extrap:+.7f}", flush=True)
print(f"R170 seed {os.environ.get('HSEED', 0)}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 "
      f"confirm mean {np.mean(d[2:]):+.7f}; P {p:.3f} p10 {q:+.7f}{'  PASS' if win else '  FAIL'}", flush=True)
