#!/usr/bin/env python3
"""vincent: independent post-build check of a candidate CSV against P5 (no shared code with build_ratkoV95.py).
Recomputes the eval-side offset increment from the component ev files with my own code:
  inc = -0.07 * f24_ev + g_swap * swap_ev + sum_k g_k * clip((x_k_ev - mean_va) / sd_va, val 0.1/99.9 pct)
then compares rank(candidate) with rank(probit(rank(P5)) + inc): if the build did what the gate tested, Spearman ~ 1 and the
regression of (probit(cand) - probit(P5)) on each component recovers its g. Also: header, row count, rowid set / order vs P5,
range, ties, NaN. Components are given as JSON {name: [g, va_path, ev_path]} (gA5 etc. pre-combined by the caller if needed).
  P5=vin/dl/box2_PROBE_P5.csv CAND=<csv> F24=<va>:<ev> SWAP=<g>:<va>:<ev> COMPS='{"cdm":[-0.0125,"..va","..ev"]}' python box/vincent_verify_build.py"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata, spearmanr
ld = lambda p: np.load(p).astype(np.float64).ravel()
pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
p5 = pd.read_csv(os.environ["P5"]); cd = pd.read_csv(os.environ["CAND"])
EV = np.load("data/eval.npz"); rid = EV["r_rowid"]
cd["rowid"] = cd["rowid"].astype(str); p5["rowid"] = p5["rowid"].astype(str); rid = rid.astype(str); v = cd.iloc[:, 1]
ok = (list(cd.columns) == list(p5.columns) and len(cd) == 529390 and cd["rowid"].is_unique and set(cd["rowid"]) == set(rid)
      and v.isna().sum() == 0 and v.min() > 0 and v.max() < 1 and (len(cd) - v.nunique()) <= 10)
print(f"format: header {list(cd.columns)} rows {len(cd)} unique {cd['rowid'].is_unique} rowid set == eval {set(cd['rowid']) == set(rid)} "
      f"order == P5 {(cd['rowid'].values == p5['rowid'].values).all()} range [{cd.iloc[:, 1].min():.7f}, {cd.iloc[:, 1].max():.7f}] "
      f"NaN {cd.iloc[:, 1].isna().sum()} ties {len(cd) - cd.iloc[:, 1].nunique()} -> {'OK' if ok else 'FAIL'}")
pos = pd.Series(np.arange(len(rid)), index=rid)
P5e = p5.set_index("rowid").iloc[:, 0].reindex(rid).values; Ce = cd.set_index("rowid").iloc[:, 0].reindex(rid).values   # eval.npz order
f24e = ld(os.environ["F24"].split(":")[1])
gs, swv, swe = os.environ["SWAP"].split(":"); gs = float(gs)
swe = ld(swe); inc = -0.07 * f24e + gs * swe
cols = {"f24": (-0.07, f24e), "swap": (gs, swe)} if np.abs(swe - f24e).max() > 0 else {}
for k, (g, va, ev) in json.loads(os.environ.get("COMPS", "{}")).items():
    a, b = ld(va), ld(ev); m, s = a.mean(), a.std(); za, zb = (a - m) / s, (b - m) / s
    lo, hi = np.percentile(za, [0.1, 99.9]); zb = np.clip(zb, lo, hi); inc += g * zb; cols[k] = (g, zb)
# (oldboy 03:51) the CSV is a rank of the full score S, so probit(cand) - probit(P5) ~ inc / sd(S): fit that common scale c first
d = pr(Ce) - pr(P5e)
if np.abs(inc).max() == 0:
    print(f"null recipe: max|probit(cand) - probit(P5)| {np.abs(d).max():.2e}"); print("VERDICT:", "PASS" if ok and np.abs(d).max() < 1e-6 else "CHECK"); sys.exit()
c = float(inc @ (d - d.mean()) / ((inc - inc.mean()) @ (inc - inc.mean())))
r0, r1 = spearmanr(Ce, P5e)[0], spearmanr(Ce, pr(P5e) + c * inc)[0]
print(f"common scale c = {c:.4f} (~1/sd of the final score) | Spearman(cand, P5) {r0:.6f} -> (cand, probit(P5) + c*inc) {r1:.7f}")
X = np.column_stack([v for _, v in cols.values()]) if cols else np.zeros((len(d), 0)); A = np.column_stack([X, np.ones(len(d))])
w = np.linalg.lstsq(A, d, rcond=None)[0]; r2 = 1 - ((d - A @ w) ** 2).sum() / ((d - d.mean()) ** 2).sum()
print(f"regress probit(cand) - probit(P5) on components: R2 {r2:.4f}; each ratio (recovered / expected) should equal c")
rat_ok = True
for (k, (g, _)), wk in zip(cols.items(), w):
    q = wk / g / c; rat_ok &= 0.75 <= q <= 1.33; print(f"  {k:14s} expected g {g:+.4f}  recovered {wk:+.5f}  ratio/c {q:5.2f}  {'ok' if 0.75 <= q <= 1.33 else 'CHECK'}")
if os.environ.get("OFF"):                       # direct check vs the build's own increment: OFF=<off_ev of candidate>:<off_ev of P5>
    a, b = (ld(x) for x in os.environ["OFF"].split(":")); dd = np.abs((a - b) - inc).max(); print(f"build off_ev - P5 off_ev vs my increment: max|d| {dd:.2e}  {'ok' if dd < 1e-6 else 'CHECK'}")
print("VERDICT:", "PASS" if ok and c > 0 and r1 > r0 and r1 >= 0.99999 and rat_ok else "CHECK" + (" (c <= 0: global sign error)" if c <= 0 else ""))
