#!/usr/bin/env python3
"""box3 JOINT GATE ON P5 (Marsellus 08:06): every model-based offset passer, jointly, on top of P5's shipped stack.
Base per house half = Caruana-48 refit of P5's member set on the train half; P5 form = probit(rank(blend)) + R + 0.105 J + OFF_P5
(box2's shipped P5 offset column, box/work/box3/probe_p5/off_va.npy). Candidates come from env COMPS, each entry one of
  name=path            additive column, z-scored on val, one g
  name=path:split      r95-style split: event mean and within part each z-scored, two g's (name.m, name.w)
  name=path:swap=<P5 part>   SWAP: replaces a P5 offset part (f24 / r102 / w6b / r95) of the same family; swap g grid 0..0.14
md5 of every path is asserted when given as path@md5. All g's are refit jointly per train half (coordinate ascent, 3 passes);
joint vs P5 and remove-one per candidate; select {0,1} / confirm {2,3}; stitched confirm-half 1000-event bootstrap.
  COMPS="newsm=box/work/x/a_va.npy@1234abcd:split;r102b=box/work/y/b_va.npy" HSEED=0 python box/box3_joint_p5.py
"""
import hashlib, importlib.util, json, multiprocessing as mp, os, sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
A2 = "box/work/box3/repro/c14a/z/a2parts"; R = np.load(f"{A2}/a1terms_va.npy").astype(np.float64); J = np.load(f"{A2}/j14cen_va.npy").astype(np.float64)
ld = lambda p: np.load(p).astype(np.float64).ravel()
def std(v):                                   # = build_ratkoV95 transform: val z + clip at val 0.1 / 99.9 pct (mia 07:56 (2))
    assert v.std() > 1e-12, "zero-variance column (e.g. the within part of an event-level column)"
    z = (v - v.mean()) / v.std(); lo, hi = np.percentile(z, [0.1, 99.9]); return np.clip(z, lo, hi)
OFF5 = ld("box/work/box3/probe_p5/off_va.npy")
PARTS = {"f24": 0.07 * ld("box/work/box3/c13in/fm_f24_va.npy"), "r102": 0.02 * ld("box/work/r102/r102_va.npy"),
         "w6b": 0.034 * ld("box/work/w6b/wolf_w6b_va.npy"), "r95": ld("box/work/box3/probe_p4/r95off_va.npy")}
_sp = sum(PARTS.values()); assert np.allclose(OFF5, _sp, atol=1e-5), f"OFF5 != sum(PARTS): max |d| {np.abs(OFF5 - _sp).max():.2e}"   # mia (3)
y = G.y.astype(int); N = len(y); E = N // 10
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10); wi = lambda v: v - em(v)
C, SWP = {}, {}
for ent in [e for e in os.environ.get("COMPS", "").split(";") if e]:
    name, spec_ = ent.split("=", 1); path, *opt = spec_.split(":"); opt = opt[0] if opt else ""
    if "@" in path:
        path, want = path.split("@"); got = hashlib.md5(open(path, "rb").read()).hexdigest()[:8]; assert got == want, f"md5 {path} {got} != {want}"
    v = ld(path); assert len(v) == N and np.isfinite(v).all(), name
    if opt == "split": C[name + ".m"] = std(em(v)); C[name + ".w"] = std(wi(v))
    elif opt.startswith("swap="): part = opt[5:]; assert part in PARTS; SWP[name] = part; C[name] = std(v)
    else: C[name] = std(v)
print("components:", list(C), "swaps:", SWP, flush=True)
CTRL = None
if os.environ.get("CTRL_SWAP"):
    _cp, _cw = os.environ["CTRL_SWAP"].split("@"); assert hashlib.md5(open(_cp, "rb").read()).hexdigest()[:8] == _cw, "CTRL_SWAP md5"
    CTRL = std(ld(_cp)); print(f"CONTROL = P5 with f24 swapped for {_cp} ({_cw}), g refit per train half on 0..0.14", flush=True)
G.kept = json.load(open("box/work/box3/repro/kept_combo14a_local.json")); Sv = G.pool("va"); X = np.column_stack([Sv[n][0] for n in Sv]).astype(np.float64)
_FW = json.load(open("box/work/r170/r170_final_weights.json")); assert _FW["names"] == list(Sv), "final-weights names != pool order"
P5W = np.array(_FW["w_p5_control_all_c4"], float)   # P5's shipped bag-16 counts on all C4 (used by fit_all: the g that would ship)
def wblend(Xm, w): return sum(float(w[j]) * Xm[:, j] for j in range(Xm.shape[1]) if w[j]) / float(np.sum(w))
def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1))); cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt
rng = np.random.default_rng(int(os.environ.get("HSEED", 0))); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
_DW = "box/work/r170/vincent_delayw_va.npy"; assert hashlib.md5(open(_DW, "rb").read()).hexdigest()[:8] == "0cdf0336"; WV = np.load(_DW).astype(np.float64)
_Tt = np.load("data/train.npz"); _vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
DDAY = np.repeat(((_Tt["e_ts"][_Tt["r_ev"][_vri][::10]] - (1737331200 + 4 * 86400)) // 86400).astype(int), 10)   # val delay day per row
_AW = "box/work/r170/actw/butch_actw4d_fine_va.npy"; assert hashlib.md5(open(_AW, "rb").read()).hexdigest()[:8] == "bd621b61"; WA = np.load(_AW).astype(np.float64)
D6C = {}   # env D6_<name>=path@md5: the component's d6 column in box5_d6_rows dec258b6 order (std on its own rows, as on val)
for k_, v_ in os.environ.items():
    if k_.startswith("D6_"):
        _p, _w = v_.split("@"); assert hashlib.md5(open(_p, "rb").read()).hexdigest()[:8] == _w, f"md5 {_p}"; D6C[k_[3:]] = std(ld(_p))
GRID = np.round(np.arange(-0.04, 0.1201, 0.005), 4)
SGRID = np.round(np.arange(0.0, 0.1401, 0.005), 4)                       # swaps: g >= 0 (mia (4))
def fit(args):
    h, names = args; tr = halves[h]
    blend = norm.ppf(rankdata(wblend(X, caruana(X[tr], y[tr]))) / (N + 1)) + R + 0.105 * J
    p5 = blend + OFF5
    if CTRL is not None:   # CTRL_SWAP (box3 13:4x, f24n like-for-like): control = P5 with f24 swapped for CTRL, its g refit on the train half like the arm's
        cb = blend + OFF5 - PARTS["f24"]; gc = float(max(SGRID, key=lambda v: AUC(y[tr], (cb + v * CTRL)[tr]))); p5 = cb + gc * CTRL
        print(f"  half {h} {names}: control g {gc}", flush=True)
    drop = sum(PARTS[SWP[k]] for k in names if k in SWP)                      # swapped-out P5 parts
    base = blend + OFF5 - (drop if not isinstance(drop, int) else 0)
    g = {k: 0.0 for k in names}; sc = lambda gg: base + sum(gg[k] * C[k] for k in names)
    for _ in range(3):
        for k in names: g[k] = float(max(SGRID if k in SWP else GRID, key=lambda v: AUC(y[tr], sc({**g, k: v})[tr])))
    s = sc(g); te = ~tr
    return h, names, g, AUC(y[te], s[te]) - AUC(y[te], p5[te]), s, p5
def fit_all(names):
    blend = norm.ppf(rankdata(wblend(X, P5W)) / (N + 1)) + R + 0.105 * J; base = blend + OFF5 - sum(PARTS[SWP[k]] for k in names if k in SWP)
    g = {k: 0.0 for k in names}; sc = lambda gg: base + sum(gg[k] * C[k] for k in names)
    for _ in range(3):
        for k in names: g[k] = float(max(SGRID if k in SWP else GRID, key=lambda vv: AUC(y, sc({**g, k: vv}))))
    return g
def d6_leg(g):
    import json as _j
    T6 = np.load("data/train.npz"); rows = np.load("box/work/r170/box5_d6_rows.npy").astype(np.int64); y6 = T6["r_click"][rows].astype(int); N6 = len(y6)
    F = _j.load(open("box/work/r170/r170_final_weights.json")); MAN = {e["name"]: e for e in _j.load(open("box/work/r170/manifest.json"))["members"]}
    cols, w = [], []
    for j_, n_ in enumerate(F["names"]):
        p_ = f"box/work/r171/d6/{n_}_d6_va.npy"
        if os.path.exists(p_):
            assert MAN[n_]["d6_md5"] == hashlib.md5(open(p_, "rb").read()).hexdigest()[:8]; cols.append(rankdata(ld(p_)) / N6); w.append(F["w_p5_control_all_c4"][j_])
    Xd = np.column_stack(cols); w = np.array(w); bl = norm.ppf(rankdata((Xd * w).sum(1) / w.sum()) / (N6 + 1))
    PD = {"f24": 0.07 * ld("box/work/r170/d6off/magpie_d6_f24.npy"), "r102": 0.02 * ld("box/work/r170/d6off/magpie_d6_r102.npy"),
          "w6b": 0.034 * ld("box/work/r170/d6off/wolf_w6b_d6.npy"), "r95": ld("box/work/r170/d6off/box5_r95off_d6.npy")}
    base = bl + sum(PD.values()); arm = base - sum(PD[SWP[k]] for k in g if k in SWP) + sum(g[k] * D6C[k] for k in g)
    vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]; ev6 = T6["r_ev"][rows].reshape(-1, 10)[:, 0]; fresh = ~np.isin(ev6, np.unique(T6["r_ev"][vri])); assert int(fresh.sum()) == 31165
    ev = np.flatnonzero(fresh); i0 = (ev[:, None] * 10 + np.arange(10)).ravel(); print(f"  d6 base fresh AUC {AUC(y6[i0], base[i0]):.6f} (R171 control 0.844194)", flush=True)
    dd = AUC(y6[i0], arm[i0]) - AUC(y6[i0], base[i0]); rb6 = np.random.default_rng(4); bs6 = []
    for _ in range(1000):
        e_ = rb6.choice(ev, len(ev)); i_ = (e_[:, None] * 10 + np.arange(10)).ravel(); bs6.append(AUC(y6[i_], arm[i_]) - AUC(y6[i_], base[i_]))
    return dd, float((np.array(bs6) > 0).mean())
ALL = list(C); sets = {"JOINT": ALL} | ({f"-{k}": [c for c in ALL if c != k] for k in ALL} if len(ALL) > 1 else {})
jobs = [(h, tuple(v)) for v in sets.values() for h in range(4)]
with mp.get_context("fork").Pool(min(len(jobs), 32)) as P: out = P.map(fit, jobs)
res = {}
for h, names, g, d, s, p5 in out: res.setdefault(names, {})[h] = (g, d, s, p5)
rb = np.random.default_rng(1)
for lab, v in sets.items():
    r = res[tuple(v)]; d = [r[h][1] for h in range(4)]; bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            tot += AUC(y[i], r[h][2][i]) - AUC(y[i], r[h][3][i])
        bs.append(tot / 2)
    bs = np.array(bs); p, q = (bs > 0).mean(), np.percentile(bs, 10)
    gm = {k: round(float(np.median([r[h][0][k] for h in range(4)])), 4) for k in v}
    win = d[2] > 0 and d[3] > 0 and p >= 0.85 and q > 0           # p10 > 0 restored (mia (5))
    # delay-weighted leg + per-delay-day (Marsellus 12:33 / 12:39, mia 12:41, as box3_r170_gate.py): same fits, weighted test AUC
    dw = [AUC(y[~halves[h]], r[h][2][~halves[h]], sample_weight=WV[~halves[h]]) - AUC(y[~halves[h]], r[h][3][~halves[h]], sample_weight=WV[~halves[h]]) for h in range(4)]
    rbw = np.random.default_rng(2); bw = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rbw.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel()
            tot += AUC(y[i], r[h][2][i], sample_weight=WV[i]) - AUC(y[i], r[h][3][i], sample_weight=WV[i])
        bw.append(tot / 2)
    pw = (np.array(bw) > 0).mean()
    per = []
    for k_ in range(3):
        dd = []
        for h in (2, 3):
            i = (~halves[h]) & (DDAY == k_); dd.append(AUC(y[i], r[h][2][i]) - AUC(y[i], r[h][3][i]))
        per.append(np.mean(dd))
    print(f"JOINTP5 {lab:14s} DELAY-WTD: confirm [{dw[2]*1e6:+.1f} {dw[3]*1e6:+.1f}]e-6 mean {np.mean(dw[2:]):+.7f} weighted P {pw:.3f} | "
          f"per delay day d0 {per[0]*1e6:+.1f} d1 {per[1]*1e6:+.1f} d2 {per[2]*1e6:+.1f}e-6", flush=True)
    print(f"JOINTP5 {lab:14s}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 mean {np.mean(d):+.7f}; "
          f"P {p:.3f} p10 {q:+.7f}; median g {gm}{'  CONFIRMED' if win else ''}", flush=True)
    # ACTIVITY leg (Marsellus 13:26, butch_actw4d_fine_va bd621b61) + LEG 5 offset variance cost (tyler 14:21 / Marsellus 14:27): box3 16:0x for angel R180
    da = [AUC(y[~halves[h]], r[h][2][~halves[h]], sample_weight=WA[~halves[h]]) - AUC(y[~halves[h]], r[h][3][~halves[h]], sample_weight=WA[~halves[h]]) for h in range(4)]
    gconf = float(np.sqrt(sum(np.mean([r[h][0][k] for h in (2, 3)]) ** 2 for k in v)))   # |g| over the arm's components, confirm-half fits
    ok5 = np.mean(d[2:]) >= 2 * 0.08 * gconf ** 2
    print(f"JOINTP5 {lab:14s} ACTIVITY: confirm [{da[2]*1e6:+.1f} {da[3]*1e6:+.1f}]e-6 mean {np.mean(da[2:]):+.7f}  {'PASS' if np.mean(da[2:]) > 0 else 'FAIL'} | "
          f"LEG5 g {gconf:.4f} bar 2kg^2 {2 * 0.08 * gconf ** 2:+.7f} vs confirm mean {np.mean(d[2:]):+.7f}  {'PASS' if ok5 else 'FAIL'}", flush=True)
    if lab == "JOINT" and D6C:
        gall = fit_all(tuple(v))   # g refit on ALL C4 val (the weight that would ship), then applied to d6
        dd6, p6 = d6_leg(gall)
        print(f"JOINTP5 {lab:14s} D6 fresh (P5-like base, g on all C4 {gall}): delta {dd6:+.7f} P {p6:.3f}  {'PASS' if dd6 > 0 and p6 >= 0.85 else 'FAIL'}", flush=True)
