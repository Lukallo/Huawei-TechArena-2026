#!/usr/bin/env python3
"""TRUE-SWAP gate on P5, 5 legs (box3, for marla's R172b 15:52: <member>_pt replaces the SHIPPED <member>). Same legs and data as
box/box3_add_gate.py; the arm REPLACES column NAME instead of adding a 30th.
  CONTROL = P5's 29 columns (decision line: arm vs shipped), or, with CTRL_VA / CTRL_D6, P5 with NAME replaced by the paired control
            column the same way (attribution line: arm vs <member>_ctl).
  per C4 house half h (default_rng(HSEED), 2 reps x 2 halves; select {0,1} / confirm {2,3}): Caruana-48 on the train half for both
  matrices, post = probit(rank(blend)) + R + 0.105 J + OFF_P5, delta on the test half.
Legs (declared box3 16:0x, before any R172b read):
  1 STANDARD        both confirm > 0, per-half event bootstrap P >= PBAR (0.95 for R172b), p10 > 0
  2 DELAY-WEIGHTED  vincent_delayw_va 0cdf0336, confirm mean > 0
  3 ACTIVITY        butch_actw4d_fine_va bd621b61, confirm mean > 0
    per-delay-day   record
  4 D6 fresh        P5-like base: the 18 C6 members, NAME's d6 column replaced by the arm's (control: shipped or CTRL_D6);
                    CONTROL counts = P5's shipped counts (or P5's bag-16 procedure on the control matrix when CTRL is given),
                    ARM counts = P5's bag-16 procedure (default_rng(1000 + b)) on the arm matrix; + P5's 4 d6 offsets; 31,165 fresh
                    events; delta > 0 and P >= PBAR
  5 VARIANCE COST   placebo = the control's NAME column + a within-event shuffle (rng 7) of (arm column - control column), at the
                    ARM's per-half counts: the cost of a change of that size with no information. PASS = confirm mean >= 2 x cost.
  NAME=box4_mnlx_g6s23s4 VA=<pt va>@md5 D6=<pt d6>@md5 [CTRL_VA=..@md5 CTRL_D6=..@md5] PBAR=0.95 HSEED=0 NP=40 python box/box3_swap_gate.py
"""
import hashlib, importlib.util, json, multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def pinned(s):
    p, want = s.split("@"); got = md5(p); assert got == want, f"md5 {p} {got} != {want}"; return p
ld = lambda p: np.load(p).astype(np.float64).ravel()
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = ld(f"{A2}/a1terms_va.npy"); J = ld(f"{A2}/j14cen_va.npy")
OFF = ld("box/work/box3/probe_p5/off_va.npy")
y = G.y.astype(int); N = len(y); E = N // 10
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); S5 = G.pool("va"); names = list(S5)
NAME = os.environ["NAME"]; assert NAME in names, f"{NAME} is not a P5 member (use box3_add_gate.py)"; j = names.index(NAME)
X0 = np.column_stack([S5[n][0] for n in names]).astype(np.float64)
new = ld(pinned(os.environ["VA"])); assert len(new) == N and np.isfinite(new).all()
Xa = X0.copy(); Xa[:, j] = G.nrm(new)
CTRL = bool(os.environ.get("CTRL_VA")); Xc = X0.copy()
if CTRL: c = ld(pinned(os.environ["CTRL_VA"])); assert len(c) == N; Xc[:, j] = G.nrm(c)
LINE = "arm vs CONTROL-swap (attribution)" if CTRL else "arm vs SHIPPED (decision)"
print(f"SWAP {NAME} [{LINE}]: corr(arm col, control col) {np.corrcoef(Xa[:, j], Xc[:, j])[0, 1]:.4f}; AUC arm {AUC(y, Xa[:, j]):.5f} control {AUC(y, Xc[:, j]):.5f}", flush=True)
PBAR = float(os.environ.get("PBAR", 0.85)); print(f"bootstrap bar P >= {PBAR} (standard + d6)", flush=True)
def wblend(X, w): return sum(float(w[k]) * X[:, k] for k in range(X.shape[1]) if w[k]) / float(np.sum(w))
def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        k = max(range(X.shape[1]), key=lambda k: AUC(yy, (cur * t + X[:, k]) / (t + 1))); cnt[k] += 1; cur = (cur * t + X[:, k]) / (t + 1)
    return cnt
rng = np.random.default_rng(int(os.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
post = lambda X, w: norm.ppf(rankdata(wblend(X, w)) / (N + 1)) + R + 0.105 * J + OFF
MAT = {"c": Xc, "a": Xa}
def job(a):
    if a[0] == "P5BAG":   # P5's exact bag-16 on ALL C4 (box3_build_va_p4.py default_rng(1000 + b))
        _, which, b = a; evr = np.arange(N)[::10]; r = np.random.default_rng(1000 + b).random(len(evr)) < 0.5
        half = np.zeros(N, bool); half[np.repeat(evr[r], 10) + np.tile(np.arange(10), r.sum())] = True
        return a, caruana(MAT[which][half], y[half])
    h, which = a; tr = halves[h]; return a, caruana(MAT[which][tr], y[tr])
jobs = [(h, w) for h in range(4) for w in "ca"] + [("P5BAG", "a", b) for b in range(16)] + ([("P5BAG", "c", b) for b in range(16)] if CTRL else [])
with mp.get_context("fork").Pool(min(len(jobs), int(os.environ.get("NP", 40)))) as P: out = dict(P.map(job, jobs, chunksize=1))
W = {(h, w): out[(h, w)] for h in range(4) for w in "ca"}
S = {(h, w): post(MAT[w], W[(h, w)]) for h in range(4) for w in "ca"}
print("NAME's Caruana count per half: control", [int(W[(h, 'c')][j]) for h in range(4)], "arm", [int(W[(h, 'a')][j]) for h in range(4)], flush=True)
DW = "box/work/r170/vincent_delayw_va.npy"; assert md5(DW) == "0cdf0336"
AW = "box/work/r170/actw/butch_actw4d_fine_va.npy"; assert md5(AW) == "bd621b61"
def leg(wt, tag, seed, rule):
    d = []
    for h in range(4):
        te = ~halves[h]; kw = {} if wt is None else {"sample_weight": wt[te]}
        d.append(AUC(y[te], S[(h, "a")][te], **kw) - AUC(y[te], S[(h, "c")][te], **kw))
    rb = np.random.default_rng(seed); bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = {} if wt is None else {"sample_weight": wt[i]}
            tot += AUC(y[i], S[(h, "a")][i], **kw) - AUC(y[i], S[(h, "c")][i], **kw)
        bs.append(tot / 2)
    bs = np.array(bs); p, q = (bs > 0).mean(), np.percentile(bs, 10); ok = rule(d, p, q)
    print(f"SWAPGATE {NAME} [{LINE}] {tag} seed {os.environ.get('HSEED', 0)}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 "
          f"confirm mean {np.mean(d[2:]):+.7f}; P {p:.3f} p10 {q:+.7f}  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, np.mean(d[2:])
ok_s, dconf = leg(None, "STANDARD", 1, lambda d, p, q: d[2] > 0 and d[3] > 0 and p >= PBAR and q > 0)
ok_w, _ = leg(np.load(DW).astype(np.float64), "DELAY-WEIGHTED", 2, lambda d, p, q: np.mean(d[2:]) > 0)
ok_a, _ = leg(np.load(AW).astype(np.float64), "ACTIVITY", 3, lambda d, p, q: np.mean(d[2:]) > 0)
T = np.load("data/train.npz"); vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
DDAY = np.repeat(((T["e_ts"][T["r_ev"][vri][::10]] - (1737331200 + 4 * 86400)) // 86400).astype(int), 10)
per = [np.mean([AUC(y[(~halves[h]) & (DDAY == k)], S[(h, "a")][(~halves[h]) & (DDAY == k)]) - AUC(y[(~halves[h]) & (DDAY == k)], S[(h, "c")][(~halves[h]) & (DDAY == k)]) for h in (2, 3)]) for k in range(3)]
print(f"SWAPGATE {NAME} [{LINE}] per-delay-day (confirm halves): d0 {per[0]*1e6:+.1f} d1 {per[1]*1e6:+.1f} d2 {per[2]*1e6:+.1f}e-6", flush=True)
# LEG 5: the change (arm col - control col), shuffled within events, added to the control column, at the ARM's counts
_pr = np.random.default_rng(7); _perm = (np.argsort(_pr.random((E, 10)), 1) + (np.arange(E) * 10)[:, None]).ravel()
Xpl = Xc.copy(); Xpl[:, j] = Xc[:, j] + (Xa[:, j] - Xc[:, j])[_perm]
dpl = np.mean([AUC(y[~halves[h]], post(Xpl, W[(h, "a")])[~halves[h]]) - AUC(y[~halves[h]], S[(h, "c")][~halves[h]]) for h in (2, 3)])
cost = max(0.0, -dpl); ok_v = dconf >= 2 * cost
print(f"SWAPGATE {NAME} [{LINE}] LEG5 variance cost: placebo (shuffled change at the arm's counts) confirm mean {dpl:+.7f} -> bar {2 * cost:+.7f}; real {dconf:+.7f}  {'PASS' if ok_v else 'FAIL'}", flush=True)
# LEG 4: d6 on the P5-like base
D6R = "box/work/r170/box5_d6_rows.npy"; assert md5(D6R) == "dec258b6"
rows = np.load(D6R).astype(np.int64); y6 = T["r_click"][rows].astype(int); N6 = len(y6)
MAN = {e["name"]: e for e in json.load(open("box/work/r170/manifest.json"))["members"]}
_F = json.load(open("box/work/r170/r170_final_weights.json")); assert _F["names"] == names
have, cols = [], []
for k, n in enumerate(names):
    p = f"box/work/r171/d6/{n}_d6_va.npy"
    if os.path.exists(p):
        assert MAN.get(n, {}).get("d6_md5") == md5(p), f"{n}: d6 md5 not cleared"; cols.append(rankdata(ld(p)) / N6); have.append(k)
assert j in have, f"{NAME} has no cleared C6 file in the P5-like base"
jj = have.index(j); Dc = np.column_stack(cols); Da = Dc.copy()
v6 = ld(pinned(os.environ["D6"])); assert len(v6) == N6 and np.isfinite(v6).all(); Da[:, jj] = rankdata(v6) / N6
if CTRL: c6 = ld(pinned(os.environ["CTRL_D6"])); assert len(c6) == N6; Dc[:, jj] = rankdata(c6) / N6
wA = np.mean([out[("P5BAG", "a", b)] for b in range(16)], 0)
wC = np.mean([out[("P5BAG", "c", b)] for b in range(16)], 0) if CTRL else np.array(_F["w_p5_control_all_c4"], float)
print(f"d6: NAME's P5-bag count control {wC[j]:.3f} arm {wA[j]:.3f} / 48", flush=True)
PD6 = {"f24": 0.07 * ld("box/work/r170/d6off/magpie_d6_f24.npy"), "r102": 0.02 * ld("box/work/r170/d6off/magpie_d6_r102.npy"),
       "w6b": 0.034 * ld("box/work/r170/d6off/wolf_w6b_d6.npy"), "r95": ld("box/work/r170/d6off/box5_r95off_d6.npy")}
off6 = sum(PD6.values())
for p_, m_ in (("magpie_d6_f24", "6f3a4afd"), ("magpie_d6_r102", "90894ee8"), ("wolf_w6b_d6", "a9416101"), ("box5_r95off_d6", "f7b82c80")):
    assert md5(f"box/work/r170/d6off/{p_}.npy") == m_, p_
s6c = norm.ppf(rankdata(wblend(Dc, wC[have])) / (N6 + 1)) + off6; s6a = norm.ppf(rankdata(wblend(Da, wA[have])) / (N6 + 1)) + off6
c4ev = np.unique(T["r_ev"][vri]); ev6 = T["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, c4ev); assert int(fresh.sum()) == 31165
ev = np.flatnonzero(fresh); i0 = (ev[:, None] * 10 + np.arange(10)).ravel()
if not CTRL: print(f"d6 control check: AUC (P5 counts, fresh) {AUC(y6[i0], s6c[i0]):.6f} (R171's 0.844194)", flush=True)
dd = AUC(y6[i0], s6a[i0]) - AUC(y6[i0], s6c[i0]); rb = np.random.default_rng(4); bs = []
for _ in range(1000):
    e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y6[i], s6a[i]) - AUC(y6[i], s6c[i]))
p6 = (np.array(bs) > 0).mean()
print(f"SWAPGATE {NAME} [{LINE}] D6 fresh UNCALIBRATED (record): delta {dd:+.7f} P {p6:.3f} p10 {np.percentile(bs, 10):+.7f}", flush=True)
sys.path.insert(0, "box"); from box3_d6cal import cal_delta   # Marsellus 16:06 binding: offsets' scales refit jointly per d6 half, both sides
_bc = norm.ppf(rankdata(wblend(Dc, wC[have])) / (N6 + 1)); _ba = norm.ppf(rankdata(wblend(Da, wA[have])) / (N6 + 1))
dcal, percal, pcal = cal_delta(y6, fresh, _bc, _ba, PD6); ok_d = dcal > 0 and pcal >= PBAR
print(f"SWAPGATE {NAME} [{LINE}] D6 fresh CALIBRATED (decides): delta {dcal:+.7f} halves [{' '.join(f'{x*1e6:+.1f}' for x in percal)}]e-6 P {pcal:.3f}  {'PASS' if ok_d else 'FAIL'}", flush=True)
print(f"SWAPGATE {NAME} [{LINE}] seed {os.environ.get('HSEED', 0)} VERDICT: standard {ok_s} delay-weighted {ok_w} activity {ok_a} d6 {ok_d} variance-cost {ok_v} -> "
      f"{'PASS (all 5 legs)' if ok_s and ok_w and ok_a and ok_d and ok_v else 'FAIL'}", flush=True)
