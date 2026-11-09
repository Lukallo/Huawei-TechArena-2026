#!/usr/bin/env python3
"""box2 GRID E runner (4 Nov): event-mean probit offsets on the P5 base, select halves {0,1} / confirm {2,3}.
Candidate column per event: z = std probit(rank(feature)) over the val events, OLS-residualised (label-free, event level) on the event
means of P5's offsets (fm_f24, R102, r95 m, W6b), re-standardised; skipped if |corr| >= 0.85 with any of those event means.
Row column = the event value on all 10 rows. Per house split k (box/work/gridE/base.npz, P5 base refit on train half k): g picked on
the train half from a symmetric grid [-0.10, 0.10] (step 0.005), delta_k = test-half AUC(base + g z) - AUC(base).
SELECT: delta_0 > 0 and delta_1 > 0.  CONFIRM (selected only): delta_2 > 0 and delta_3 > 0, and a 1000-event bootstrap of the mean
confirm delta (events resampled within the test halves of splits 2 and 3) with P(> 0) >= 0.85 and p10 > 0.
Products mode (PAIRS=1): event-level products of two features' z (both standardised), residualised the same way.
usage: [PAIRS=1] [NJ=90] python box/box2_gridE_run.py   -> box/work/gridE/grid_<tag>.tsv
"""
import multiprocessing as mp, os, sys, time
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
C = "/home/dcvetkovic/work/perftest/combo_in"; W = "box/work/gridE"
B = np.load(f"{W}/base.npz"); y, TR, BASE = B["y"], B["tr"], B["base"]; N = len(y); E = N // 10
FV = np.load(f"{W}/feats_val.npz"); FX, FN = FV["F"], [str(n) for n in FV["names"]]
EXCL = {"time_dow", "e_dt", "s_new_items", "s_distinct_items"}         # shape differs val vs eval / constant
L = lambda p: np.load(p).astype(np.float64).ravel()
EXIST = {"f24": L(f"{C}/fm_f24_va.npy"), "R102": L("box/work/r102/r102_va.npy"), "r95m": L("box/work/r95m_va.npy"), "W6b": L(f"{C}/wolf_w6b_va.npy")}
EM = np.column_stack([v.reshape(E, 10).mean(1) for v in EXIST.values()]); EM = (EM - EM.mean(0)) / EM.std(0)
Q = np.column_stack([np.ones(E), EM])
zs = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))


def resid(z):
    c = np.array([abs(np.corrcoef(z, EM[:, j])[0, 1]) for j in range(EM.shape[1])])
    r = z - Q @ np.linalg.lstsq(Q, z, rcond=None)[0]
    return r / (r.std() + 1e-12), c


GRID = np.round(np.arange(-0.10, 0.1001, 0.005), 3)
TE = [np.flatnonzero(~TR[k]) for k in range(4)]


def score(k, col):
    tr, te = TR[k], ~TR[k]; b = BASE[k]
    g = max(GRID, key=lambda g: AUC(y[tr], b[tr] + g * col[tr]))
    return float(g), AUC(y[te], b[te] + g * col[te]) - AUC(y[te], b[te])


def boot(col, gs):
    rb = np.random.default_rng(7); out = []
    ev_k = [np.unique(TE[k] // 10) for k in (2, 3)]
    for _ in range(1000):
        d = []
        for j, k in enumerate((2, 3)):
            e = rb.choice(ev_k[j], len(ev_k[j])); i = (e[:, None] * 10 + np.arange(10)).ravel(); b = BASE[k]
            d.append(AUC(y[i], b[i] + gs[j] * col[i]) - AUC(y[i], b[i]))
        out.append(np.mean(d))
    out = np.array(out); return float((out > 0).mean()), float(np.percentile(out, 10))


def job(item):
    name, ze = item
    r, c = resid(ze)
    if c.max() >= 0.85:
        return name, None, f"skip corr {c.max():.2f} with {list(EXIST)[int(c.argmax())]}"
    col = np.repeat(r, 10)
    s = [score(k, col) for k in (0, 1)]
    if not (s[0][1] > 0 and s[1][1] > 0):
        return name, (s, None, None), ""
    cf = [score(k, col) for k in (2, 3)]
    if not (cf[0][1] > 0 and cf[1][1] > 0):
        return name, (s, cf, None), ""
    return name, (s, cf, boot(col, [cf[0][0], cf[1][0]])), ""


if __name__ == "__main__":
    PAIRS = os.environ.get("PAIRS") == "1"; NJ = int(os.environ.get("NJ", 90))
    keep = [j for j, n in enumerate(FN) if n not in EXCL and FX[:, j].std() > 0]
    Z = {FN[j]: zs(FX[:, j]) for j in keep}
    if PAIRS:
        ks = list(Z); items = [(f"{a}*{b}", (lambda p: (p - p.mean()) / p.std())(Z[a] * Z[b])) for i, a in enumerate(ks) for b in ks[i + 1:]]
    else:
        items = list(Z.items())
    say(f"{'pairs' if PAIRS else 'singles'}: {len(items)} candidates, {NJ} procs")
    with mp.get_context("fork").Pool(NJ) as pool:
        res = pool.map(job, items, chunksize=1)
    tag = "pairs" if PAIRS else "singles"; rows = []
    for name, r, note in res:
        if r is None:
            rows.append((name, "skip", note)); continue
        s, cf, bt = r; sel = np.mean([x[1] for x in s])
        line = f"{name}\tselect {sel:+.6f} [{s[0][1] * 1e6:+.0f} {s[1][1] * 1e6:+.0f}]e-6 g {s[0][0]} {s[1][0]}"
        if cf is not None:
            line += f"\tconfirm [{cf[0][1] * 1e6:+.0f} {cf[1][1] * 1e6:+.0f}]e-6 g {cf[0][0]} {cf[1][0]}"
        if bt is not None:
            line += f"\tboot P {bt[0]:.3f} p10 {bt[1]:+.6f}" + ("\tCONFIRMED" if bt[0] >= 0.85 and bt[1] > 0 else "")
        rows.append((name, sel, line))
    with open(f"{W}/grid_{tag}.tsv", "w") as fh:
        for r in sorted(rows, key=lambda r: -r[1] if isinstance(r[1], float) else 1e9):
            fh.write((r[2] if isinstance(r[1], float) else f"{r[0]}\t{r[1]}\t{r[2]}") + "\n")
    n_sel = sum(1 for r in res if r[1] is not None and r[1][1] is not None); n_cf = sum(1 for r in res if r[1] is not None and r[1][2] is not None and r[1][2][0] >= .85 and r[1][2][1] > 0)
    say(f"GRIDE_OK {tag}: {len(items)} candidates, {sum(1 for r in res if r[1] is None)} skipped (corr), selected {n_sel}, CONFIRMED {n_cf}")
