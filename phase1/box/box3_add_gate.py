#!/usr/bin/env python3
"""ADD gate on P5, the 5-leg rule (leg 5 = variance cost, Marsellus 14:27) (Marsellus 12:33 / 12:39 / 13:26, mia 13:18), box3. For NP11 (marla 13:45 / 13:47) and any new member.
Arms per C4 house half h (gate.py data, default_rng(HSEED), 2 reps x 2 halves; select {0,1} / confirm {2,3}):
  CONTROL = P5's 29-member pool, Caruana-48 on the train half (BAG bags of a random half of it, default 1 = the P9 gate's form)
  ARM     = the same with the new member added (30 columns)
  both -> probit(rank(blend)) + R + 0.105 J + OFF_P5 (box2's shipped offset column), delta on the test half.
Legs (all printed; declared before any read):
  STANDARD        both confirm > 0, per-half event bootstrap P >= 0.85, p10 > 0
  DELAY-WEIGHTED  vincent_delayw_va 0cdf0336, confirm mean > 0
  ACTIVITY        butch_actw4d_fine_va bd621b61 (Marsellus 13:26), confirm mean > 0
  per-delay-day   d0 / d1 / d2 confirm-half deltas (record; d2 sign reported)
  D6              Caruana on ALL C4 (both arms) -> blends on d6 from the members' C6 files (R171's manifest md5s; members with no
                  C6 file dropped from BOTH arms) + the new member's d6 file, + P5's d6 offsets (f24, R102, W6b, r95 f7b82c80);
                  fresh d6 events (31,165, not in the C4 pool), 1000-event bootstrap; delta > 0, P >= 0.85.
  NAME=fableB_np11 VA=<pool va_rowidx-order va file>@md5 D6=<box5_d6_rows-order d6 file>@md5 HSEED=0 NP=32 python box/box3_add_gate.py
"""
import hashlib, importlib.util, json, multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def pinned(spec_):
    p, want = spec_.split("@"); got = md5(p); assert got == want, f"md5 {p} {got} != {want}"; return p
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy").astype(np.float64); J = np.load(f"{A2}/j14cen_va.npy").astype(np.float64)
OFF = np.load("box/work/box3/probe_p5/off_va.npy").astype(np.float64).ravel()
y = G.y.astype(int); N = len(y); E = N // 10
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); S5 = G.pool("va"); names = list(S5)
NAME = os.environ["NAME"]; assert NAME not in names, f"{NAME} is already a P5 member (use the swap gate)"
new = np.load(pinned(os.environ["VA"])).astype(np.float64).ravel(); assert len(new) == N and np.isfinite(new).all(), "va file: pool va_rowidx order, 479,090 rows"
X5 = np.column_stack([S5[n][0] for n in names]).astype(np.float64); X6 = np.column_stack([X5, G.nrm(new)])
print(f"ADD {NAME}: AUC {AUC(y, new):.5f}; max |corr| to a P5 member {max(abs(np.corrcoef(X6[:, -1], X5[:, k])[0, 1]) for k in range(X5.shape[1])):.4f}", flush=True)
def wblend(X, w): return sum(float(w[k]) * X[:, k] for k in range(X.shape[1]) if w[k]) / float(np.sum(w))
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        k = max(range(X.shape[1]), key=lambda k: AUC(yy, (cur * t + X[:, k]) / (t + 1))); cnt[k] += 1; cur = (cur * t + X[:, k]) / (t + 1)
    return cnt
rng = np.random.default_rng(int(os.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
NB = int(os.environ.get("BAG", 1)); ALLC4 = 4
post = lambda X, w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J + OFF
def fit(args):
    h, arm, b = args; X = X5 if arm == 5 else X6
    tr = np.ones(N, bool) if h == ALLC4 else halves[h]
    if NB > 1:
        r = np.random.default_rng(10_000 * h + b); tr = tr & np.repeat(r.random(E) < 0.5, 10)
    return args, caruana(X[tr], y[tr])
def p5bag(b):   # P5's exact BAG-16 halves on ALL C4 (box3_build_va_p4.py: default_rng(1000 + b)), on the 30 columns (Marsellus 14:40 d6 leg)
    evr = np.arange(N)[::10]; r = np.random.default_rng(1000 + b).random(len(evr)) < 0.5
    half = np.zeros(N, bool); half[np.repeat(evr[r], 10) + np.tile(np.arange(10), r.sum())] = True
    return ("P5BAG", b), caruana(X6[half], y[half])
jobs = [(h, a, b) for h in range(5) for a in (5, 6) for b in range(NB)]
def _run(j): return p5bag(j[1]) if j[0] == "P5BAG" else fit(j)
with mp.get_context("fork").Pool(min(len(jobs) + 16, int(os.environ.get("NP", 32)))) as P: out = dict(P.map(_run, jobs + [("P5BAG", b) for b in range(16)], chunksize=1))
W6P5 = np.mean([out[("P5BAG", b)] for b in range(16)], 0)
_F = json.load(open("box/work/r170/r170_final_weights.json")); assert _F["names"] == names, "final-weights names != pool order"
W5P5 = np.array(_F["w_p5_control_all_c4"], float)   # P5's shipped counts (REPRO-identical to the bag-16 on all C4)
W = {(h, a): np.mean([out[(h, a, b)] for b in range(NB)], 0) for h in range(5) for a in (5, 6)}
S = {(h, a): post(X5 if a == 5 else X6, W[(h, a)]) for h in range(4) for a in (5, 6)}
print("new member's Caruana count per half:", [round(float(W[(h, 6)][-1]), 2) for h in range(4)], "| on all C4:", round(float(W[(4, 6)][-1]), 2), flush=True)
DW = "box/work/r170/vincent_delayw_va.npy"; assert md5(DW) == "0cdf0336"
AW = "box/work/r170/actw/butch_actw4d_fine_va.npy"; assert md5(AW) == "bd621b61"
def leg(wt, tag, seed, rule):
    d = []
    for h in range(4):
        te = ~halves[h]; kw = {} if wt is None else {"sample_weight": wt[te]}
        d.append(AUC(y[te], S[(h, 6)][te], **kw) - AUC(y[te], S[(h, 5)][te], **kw))
    rb = np.random.default_rng(seed); bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = {} if wt is None else {"sample_weight": wt[i]}
            tot += AUC(y[i], S[(h, 6)][i], **kw) - AUC(y[i], S[(h, 5)][i], **kw)
        bs.append(tot / 2)
    bs = np.array(bs); p, q = (bs > 0).mean(), np.percentile(bs, 10); ok = rule(d, p, q)
    print(f"ADDGATE {NAME} {tag} seed {os.environ.get('HSEED', 0)}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 "
          f"confirm mean {np.mean(d[2:]):+.7f}; P {p:.3f} p10 {q:+.7f}  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok
# LEG 5, variance-cost bar (Marsellus 14:27 / tyler 14:21, k = 0.08): confirm-half net gain >= 2 k g^2. For a Caruana member the implied
# weight g (declared box3 14:3x, before any read) = Caruana share (count / 48, mean over the confirm halves' arms) x sd of the
# member's standardised probit-rank column RESIDUALISED on the control's probit(rank(blend)) on that half = the size of the new,
# orthogonal perturbation it injects. The naive share-only g is printed too (record).
KNOISE = 0.08
def gimpl():
    gs, gn = [], []
    for h in (2, 3):
        sh = W[(h, 6)][-1] / W[(h, 6)].sum(); zc = norm.ppf(rankdata(wblend(X5, W[(h, 5)])) / (N + 1)); zm = norm.ppf(rankdata(new) / (N + 1))
        zm = (zm - zm.mean()) / zm.std(); zc = (zc - zc.mean()) / zc.std(); res = zm - (zm @ zc / (zc @ zc)) * zc
        gs.append(sh * res.std()); gn.append(sh)
    return float(np.mean(gs)), float(np.mean(gn))
G_IMPL, G_NAIVE = gimpl()
_dconf = np.mean([AUC(y[~halves[h]], S[(h, 6)][~halves[h]]) - AUC(y[~halves[h]], S[(h, 5)][~halves[h]]) for h in (2, 3)])
# DECIDING form of leg 5 (mia 14:37, declared box3 14:4x before any read): member-space PLACEBO = the member shuffled within each
# event (rng 7: same marginal, no information), entered at the REAL member's own per-half Caruana counts (no refit); its confirm-half
# delta vs control is the measured noise cost. PASS = real confirm mean >= 2 x max(0, -placebo confirm mean). The k g^2 line is record.
_pr = np.random.default_rng(7); _perm = np.argsort(_pr.random((E, 10)), 1) + (np.arange(E) * 10)[:, None]
Xpl = np.column_stack([X5, X6[:, -1][_perm.ravel()]])
_dpl = np.mean([AUC(y[~halves[h]], post(Xpl, W[(h, 6)])[~halves[h]]) - AUC(y[~halves[h]], S[(h, 5)][~halves[h]]) for h in (2, 3)])
cost = max(0.0, -_dpl); ok_v = _dconf >= 2 * cost
print(f"ADDGATE {NAME} LEG5 variance cost: PLACEBO (within-event shuffle at the real counts) confirm mean {_dpl:+.7f} -> bar 2 x cost = {2 * cost:+.7f}; "
      f"real confirm mean {_dconf:+.7f}  {'PASS' if ok_v else 'FAIL'} | record: implied g {G_IMPL:.4f} bar 2kg^2 {2 * KNOISE * G_IMPL ** 2:+.7f}, "
      f"naive share {G_NAIVE:.4f} bar {2 * KNOISE * G_NAIVE ** 2:+.7f}", flush=True)
PBAR = float(os.environ.get("PBAR", 0.85))   # 0.95 for a second look at a family (mia 14:08: NP11 v2)
print(f"bootstrap bar P >= {PBAR} (standard + d6)", flush=True)
ok_s = leg(None, "STANDARD", 1, lambda d, p, q: d[2] > 0 and d[3] > 0 and p >= PBAR and q > 0)
ok_w = leg(np.load(DW).astype(np.float64), "DELAY-WEIGHTED", 2, lambda d, p, q: np.mean(d[2:]) > 0)
ok_a = leg(np.load(AW).astype(np.float64), "ACTIVITY", 3, lambda d, p, q: np.mean(d[2:]) > 0)
T = np.load("data/train.npz"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
DDAY = np.repeat(((T["e_ts"][T["r_ev"][vri][::10]] - (1737331200 + 4 * 86400)) // 86400).astype(int), 10)
per = [np.mean([AUC(y[(~halves[h]) & (DDAY == k)], S[(h, 6)][(~halves[h]) & (DDAY == k)]) - AUC(y[(~halves[h]) & (DDAY == k)], S[(h, 5)][(~halves[h]) & (DDAY == k)]) for h in (2, 3)]) for k in range(3)]
print(f"ADDGATE {NAME} per-delay-day (confirm halves): d0 {per[0]*1e6:+.1f} d1 {per[1]*1e6:+.1f} d2 {per[2]*1e6:+.1f}e-6", flush=True)
# ---- D6 leg (R171's machinery)
ok_d = None
if os.environ.get("D6"):
    D6R = "box/work/r170/box5_d6_rows.npy"; assert md5(D6R) == "dec258b6"
    rows = np.load(D6R).astype(np.int64); y6 = T["r_click"][rows].astype(int); N6 = len(y6); E6 = N6 // 10
    MAN = {e["name"]: e for e in json.load(open("box/work/r170/manifest.json"))["members"]}
    cols, have = [], []
    for k, n in enumerate(names):
        p = f"box/work/r171/d6/{n}_d6_va.npy"
        if os.path.exists(p):
            assert MAN.get(n, {}).get("d6_md5") == md5(p), f"{n}: d6 md5 not cleared"; cols.append(rankdata(np.load(p).astype(np.float64).ravel()) / N6); have.append(k)
    v6 = np.load(pinned(os.environ["D6"])).astype(np.float64).ravel(); assert len(v6) == N6 and np.isfinite(v6).all()
    X6d = np.column_stack(cols + [rankdata(v6) / N6]); X5d = X6d[:, :-1]
    # Marsellus 14:40 / mia 14:39: P5-LIKE d6 base = the 18 C6 members at P5's OWN counts (control) vs P5's bag-16 procedure with the member added (arm)
    w5, w6 = W5P5[have], np.append(W6P5[:-1][have], W6P5[-1])
    drop = [k for k in range(len(names)) if k not in have]
    print(f"d6: {len(have)} / {len(names)} P5 members at C6; member's P5-bag count {W6P5[-1]:.3f} / 48; dropped weight share control {W5P5[drop].sum() / W5P5.sum():.3f} arm {W6P5[:-1][drop].sum() / W6P5.sum():.3f}", flush=True)
    PD6 = {}
    for _k, _p, _g, _m in (("f24", "box/work/r170/d6off/magpie_d6_f24.npy", 0.07, "6f3a4afd"), ("r102", "box/work/r170/d6off/magpie_d6_r102.npy", 0.02, "90894ee8"),
                           ("w6b", "box/work/r170/d6off/wolf_w6b_d6.npy", 0.034, "a9416101"), ("r95", "box/work/r170/d6off/box5_r95off_d6.npy", 1.0, "f7b82c80")):
        assert md5(_p) == _m, f"d6 offset md5 {_p}"; PD6[_k] = _g * np.load(_p).astype(np.float64).ravel()
    off6 = sum(PD6.values())
    s5 = norm.ppf(rankdata(wblend(X5d, w5)) / (N6 + 1)) + off6; s6 = norm.ppf(rankdata(wblend(X6d, w6)) / (N6 + 1)) + off6
    c4ev = np.unique(T["r_ev"][vri]); ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, c4ev); assert int(fresh.sum()) == 31165
    ev = np.flatnonzero(fresh); i0 = (ev[:, None] * 10 + np.arange(10)).ravel(); dd = AUC(y6[i0], s6[i0]) - AUC(y6[i0], s5[i0])
    rb = np.random.default_rng(4); bs = []
    for _ in range(1000):
        e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y6[i], s6[i]) - AUC(y6[i], s5[i]))
    p6 = (np.array(bs) > 0).mean()
    print(f"d6 control check: AUC (P5 counts, fresh) {AUC(y6[i0], s5[i0]):.6f} (R171's P5-weights fresh AUC was 0.844194)", flush=True)
    print(f"ADDGATE {NAME} D6 fresh UNCALIBRATED (record): delta {dd:+.7f} P {p6:.3f} p10 {np.percentile(bs, 10):+.7f}", flush=True)
    sys.path.insert(0, "box"); from box3_d6cal import cal_delta   # Marsellus 16:06 binding rule: offsets' scales refit jointly per d6 half, both sides
    _bc = norm.ppf(rankdata(wblend(X5d, w5)) / (N6 + 1)); _ba = norm.ppf(rankdata(wblend(X6d, w6)) / (N6 + 1))
    dcal, percal, pcal = cal_delta(y6, fresh, _bc, _ba, PD6); ok_d = dcal > 0 and pcal >= PBAR
    print(f"ADDGATE {NAME} D6 fresh CALIBRATED (decides): delta {dcal:+.7f} halves [{' '.join(f'{x*1e6:+.1f}' for x in percal)}]e-6 P {pcal:.3f}  {'PASS' if ok_d else 'FAIL'}", flush=True)
print(f"ADDGATE {NAME} seed {os.environ.get('HSEED', 0)} VERDICT: standard {ok_s} delay-weighted {ok_w} activity {ok_a} d6 {ok_d} variance-cost {ok_v} -> "
      f"{'PASS (all 5 legs)' if ok_s and ok_w and ok_a and ok_d and ok_v else 'FAIL'}", flush=True)
