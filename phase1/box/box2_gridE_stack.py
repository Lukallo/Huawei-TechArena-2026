#!/usr/bin/env python3
"""box2 GRID E round 2 (Marsellus 02:23): event-level offsets ON THE BUNDLE BASE, singles + greedy forward stack.
Base per house split k = P5 split base (box/work/gridE/base.npz) + D, D = B176_va - P5_va (box3's bundle offsets at its fixed median
g's, full-val; the members are P5's, so the per-split refit only changes the blend part). Candidates (event features, both sides from
box/box2_gridE_feats.py): z = std probit(rank), OLS-residualised on the event means of every offset column in B176 (fm_f24, bu03,
R102, r95 m, W6b, gE t_b14_max, and D itself), re-standardised; skipped if |corr| >= 0.85 with any of them.
(1) singles: g symmetric [-0.10, 0.10] on train half k; select = both splits {0,1} > 0; confirm = both {2,3} > 0 + confirm-half
    1000-event bootstrap P >= 0.85, p10 > 0.
(2) greedy forward stack on the SELECT halves only (each step adds the column with the best mean select delta given the columns
    already in, all earlier g's kept per split), stop when the step gain < 1e-6 or 8 columns; then the final stack is scored on the
    confirm halves {2,3} (its g's refit per confirm train half, same greedy order) + bootstrap.
usage: B176=<B176_va.npy> python box/box2_gridE_stack.py [cand,...]
"""
import multiprocessing as mp, os, sys, time
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
C = "/home/dcvetkovic/work/perftest/combo_in"; W = "box/work/gridE"
L = lambda p: np.load(p).astype(np.float64).ravel()
Bz = np.load(f"{W}/base.npz"); y, TR = Bz["y"], Bz["tr"]; N = len(y); E = N // 10
D = L(os.environ["B176"]) - L(f"{C}/box2_PROBE_P5_va.npy")
BASE = Bz["base"] + D[None, :]
FV = np.load(f"{W}/feats_val.npz"); FX, FN = FV["F"], [str(n) for n in FV["names"]]
offs = {"fm_f24": L(f"{C}/fm_f24_va.npy"), "bu03": L(f"{C}/magpie_f24bu03_va.npy"), "R102": L("box/work/r102/r102_va.npy"),
        "r95m": L("box/work/r95m_va.npy"), "W6b": L(f"{C}/wolf_w6b_va.npy"), "tb14max": L(f"{W}/box2_gE_tb14max_va.npy"), "D": D}
EM = np.column_stack([v.reshape(E, 10).mean(1) for v in offs.values()]); EM = (EM - EM.mean(0)) / (EM.std(0) + 1e-12)
Q = np.column_stack([np.ones(E), EM])
zs = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
GRID = np.round(np.arange(-0.10, 0.1001, 0.005), 3)
TE = [np.flatnonzero(~TR[k]) for k in range(4)]


def column(name):
    z = np.prod([zs(FX[:, FN.index(p)]) for p in name.split("*")], 0) if "*" in name else zs(FX[:, FN.index(name)])
    z = (z - z.mean()) / z.std()
    c = np.abs([np.corrcoef(z, EM[:, j])[0, 1] for j in range(EM.shape[1])])
    r = z - Q @ np.linalg.lstsq(Q, z, rcond=None)[0]
    return np.repeat(r / (r.std() + 1e-12), 10), c


def fit(k, b, col):
    tr, te = TR[k], ~TR[k]
    g = max(GRID, key=lambda g: AUC(y[tr], b[tr] + g * col[tr]))
    return float(g), AUC(y[te], b[te] + g * col[te]) - AUC(y[te], b[te])


def boot(cols_g, base_k):   # cols_g: per confirm split j, the summed offset column added to base
    rb = np.random.default_rng(7); ev_k = [np.unique(TE[k] // 10) for k in (2, 3)]; out = []
    for _ in range(1000):
        d = []
        for j, k in enumerate((2, 3)):
            e = rb.choice(ev_k[j], len(ev_k[j])); i = (e[:, None] * 10 + np.arange(10)).ravel(); b = base_k[k]
            d.append(AUC(y[i], b[i] + cols_g[j][i]) - AUC(y[i], b[i]))
        out.append(np.mean(d))
    out = np.array(out); return float((out > 0).mean()), float(np.percentile(out, 10))


def single(name):
    col, c = column(name)
    if c.max() >= 0.85:
        return name, None, f"skip corr {c.max():.2f} with {list(offs)[int(c.argmax())]}"
    s = [fit(k, BASE[k], col) for k in (0, 1)]
    cf = [fit(k, BASE[k], col) for k in (2, 3)]
    bt = boot([cf[0][0] * col, cf[1][0] * col], BASE) if (cf[0][1] > 0 and cf[1][1] > 0) else None
    return name, (s, cf, bt), ""


if __name__ == "__main__":
    CANDS = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    if os.environ.get("PAIRS") == "1":   # all event-level products of the non-excluded features
        EX = {"time_dow", "e_dt", "s_new_items", "s_distinct_items", "t_b14_max"}; base_ = [n for j, n in enumerate(FN) if n not in EX and FX[:, j].std() > 0]
        CANDS = [f"{a}*{b}" for i, a in enumerate(base_) for b in base_[i + 1:]]
    if CANDS is None:
        EXCL = {"time_dow", "e_dt", "s_new_items", "s_distinct_items", "t_b14_max"}
        CANDS = [n for j, n in enumerate(FN) if n not in EXCL and FX[:, j].std() > 0]
    say(f"B176 base: D sd {D.std():.4f}; base test AUCs {[round(AUC(y[~TR[k]], BASE[k][~TR[k]]), 5) for k in range(4)]}; {len(CANDS)} candidates")
    with mp.get_context("fork").Pool(min(90, len(CANDS))) as pool:
        res = pool.map(single, CANDS, chunksize=1)
    rows = []
    for name, r, note in res:
        if r is None:
            rows.append((-9, f"{name}\tskip\t{note}")); continue
        s, cf, bt = r; sel = np.mean([x[1] for x in s])
        line = (f"{name}\tselect {sel:+.6f} [{s[0][1]*1e6:+.0f} {s[1][1]*1e6:+.0f}]e-6\tconfirm [{cf[0][1]*1e6:+.0f} {cf[1][1]*1e6:+.0f}]e-6 g {cf[0][0]} {cf[1][0]}"
                + (f"\tboot P {bt[0]:.3f} p10 {bt[1]:+.6f}" + ("\tCONFIRMED" if (s[0][1] > 0 and s[1][1] > 0 and bt[0] >= .85 and bt[1] > 0) else "") if bt else ""))
        rows.append((sel, line))
    rows.sort(key=lambda r: -r[0])
    open(f"{W}/r2_{os.environ.get('TAG', 'singles')}.tsv", "w").write("\n".join(r[1] for r in rows) + "\n")
    say("singles done; top:"); [print("   ", r[1][:230]) for r in rows[:12]]
    # ---- greedy forward stack on the select halves
    sel_ok = [n for n, r, _ in res if r is not None and r[0][0][1] > 0 and r[0][1][1] > 0]
    sel_ok = sorted(sel_ok, key=lambda n: -np.mean([x[1] for x in dict((a, b) for a, b, _ in res)[n][0]]))[:int(os.environ.get("TOPK", 30))]   # greedy over the top-K by select only
    COL = {n: column(n)[0] for n in sel_ok}
    cur = {k: BASE[k].copy() for k in range(4)}; chosen = []; total = 0.0
    while sel_ok and len(chosen) < 8:
        best = None
        for n in [n for n in sel_ok if n not in chosen]:
            fs = [fit(k, cur[k], COL[n]) for k in (0, 1)]; m = np.mean([f[1] for f in fs])
            if best is None or m > best[1]:
                best = (n, m, fs)
        if best is None or best[1] < 1e-6:
            break
        n, m, fs = best; chosen.append(n); total += m
        for k in range(4):
            g = fs[k][0] if k < 2 else fit(k, cur[k], COL[n])[0]
            cur[k] = cur[k] + g * COL[n]
        say(f"stack +{n}: select step {m:+.6f}, cumulative {total:+.6f}")
    if chosen:
        conf = [AUC(y[~TR[k]], cur[k][~TR[k]]) - AUC(y[~TR[k]], BASE[k][~TR[k]]) for k in (2, 3)]
        P, q = boot([cur[2] - BASE[2], cur[3] - BASE[3]], BASE)
        ok = conf[0] > 0 and conf[1] > 0 and P >= .85 and q > 0
        say(f"STACK {chosen}: select {total:+.6f}; CONFIRM [{conf[0]*1e6:+.1f} {conf[1]*1e6:+.1f}]e-6 mean {np.mean(conf):+.6f}; boot P {P:.3f} p10 {q:+.6f}"
            f"{'  CONFIRMED' if ok else '  not confirmed'}")
    say("STACK_OK")
