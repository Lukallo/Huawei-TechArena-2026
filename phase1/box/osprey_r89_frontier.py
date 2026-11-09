#!/usr/bin/env python3
"""osprey R89 frontier scan: every *_va.npy member on box-results (downloaded to ../box6_dl/r89), mapped to pool va_rowidx order,
scored against combo13s's val side (box2_combo13s_va.npy): alone AUC, within-event Spearman vs combo13s, and the pretest house ADD
(box/pretest.py's exact rule: Caruana-48 over [base, cand] on 2 reps x 2 event halves of default_rng(0), test-half delta) + weight.
Row mapping per file X_va.npy: X_Rva.npy; else X minus a seed / variant suffix (s4 / s8 / s23 / s01 / gs4 / _4s / digits) + _Rva;
else the Rva file of the same length with the longest common name prefix; else pool order if len == 479,090. Files whose rows don't
cover every pool val row are skipped (logged).
  python box/osprey_r89_frontier.py   -> research_notes/2026-11-03_osprey_r89_frontier.tsv + a printed table
"""
import glob
import multiprocessing as mp
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

D = "../box6_dl/r89"
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; n = len(y)
ev = np.load("data/train.npz")["r_ev"][vri]
nrm = lambda x: rankdata(x) / len(x)
base = nrm(np.load(f"{D}/box2_combo13s_va.npy").ravel()); assert len(base) == n
rng = np.random.default_rng(0); HALVES = []
for _ in range(2):
    h = np.repeat(rng.random(n // 10) < 0.5, 10); HALVES += [h, ~h]
df0 = pd.DataFrame({"e": ev}); rb = df0.assign(b=base).groupby("e")["b"].rank(); rb = rb - rb.groupby(df0["e"]).transform("mean")
RV = {os.path.basename(p): np.load(p, mmap_mode="r") for p in glob.glob(f"{D}/*_Rva.npy")}
RVLEN = {k: len(v) for k, v in RV.items()}


def rows_for(name, L):
    stem = name[:-len("_va.npy")]
    cands = [stem + "_Rva.npy"]
    for pat in (r"s\d+$", r"_?\d+s$", r"gs\d+$", r"_s\d+$", r"\d+$", r"_seed\d+$"):
        st = re.sub(pat, "", stem)
        if st != stem:
            cands += [st + "_Rva.npy", st + "g_Rva.npy"]
    for c in cands:
        if c in RV and RVLEN[c] == L:
            return c
    same = [k for k, l in RVLEN.items() if l == L]
    if same:
        best = max(same, key=lambda k: len(os.path.commonprefix([k, stem])))
        if len(os.path.commonprefix([best, stem])) >= 6:
            return best
    return "POOL" if L == n else None


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


def score(path):
    name = os.path.basename(path)
    try:
        v = np.load(path).ravel().astype(np.float64)
    except Exception as e:
        return dict(name=name, note=f"load fail {e}")
    if not np.isfinite(v).all():
        return dict(name=name, note="non-finite")
    rk = rows_for(name, len(v))
    if rk is None:
        return dict(name=name, note=f"no rows (len {len(v)})")
    if rk != "POOL":
        r = np.asarray(RV[rk]); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
        if np.isnan(pos).any():
            return dict(name=name, note=f"rows {rk} miss {int(np.isnan(pos).sum())} pool rows")
        v = v[pos.astype(int)]
    v = nrm(v); alone = roc_auc_score(y, v)
    ra = df0.assign(a=v).groupby("e")["a"].rank(); ra = ra - ra.groupby(df0["e"]).transform("mean")
    num = (ra * rb).groupby(df0["e"]).sum(); den = np.sqrt((ra ** 2).groupby(df0["e"]).sum() * (rb ** 2).groupby(df0["e"]).sum())
    rho = float((num / den.replace(0, np.nan)).mean())
    X = np.column_stack([base, v]); hd = []; wn = []
    for tr in HALVES:
        te = ~tr; wc = caruana(X[tr], y[tr]); hd.append(roc_auc_score(y[te], X[te] @ wc) - roc_auc_score(y[te], base[te])); wn.append(wc[1])
    hd = np.array(hd)
    return dict(name=name, rows=rk, alone=alone, rho=rho, add=hd.mean(), k=int((hd > 0).sum()), w=float(np.mean(wn)), note="")


if __name__ == "__main__":
    files = sorted(p for p in glob.glob(f"{D}/*_va.npy") if os.path.basename(p) != "box2_combo13s_va.npy")
    with mp.get_context("fork").Pool(int(os.environ.get("NP", 24))) as P:
        res = P.map(score, files, chunksize=1)
    R = pd.DataFrame(res)
    ok = R[R.note == ""].sort_values("add", ascending=False)
    R.to_csv("research_notes/2026-11-03_osprey_r89_frontier.tsv", sep="\t", index=False, float_format="%.5f")
    print(f"{len(files)} files: {len(ok)} scored, {len(R) - len(ok)} skipped")
    print(R[R.note != ""][["name", "note"]].to_string(index=False))
    pd.set_option("display.width", 200)
    print("\nTOP 15 by ADD over combo13s:"); print(ok.head(15)[["name", "alone", "rho", "add", "k", "w", "rows"]].to_string(index=False))
    fr = ok[(ok.alone >= 0.814) & (ok.rho <= 0.95)]
    print(f"\nFLAG alone >= 0.814 AND rho <= 0.95: {len(fr)}"); print(fr[["name", "alone", "rho", "add", "k", "w"]].to_string(index=False))
    # Pareto frontier (higher alone, lower rho)
    s = ok.sort_values("alone", ascending=False); front = []; best_rho = 9
    for _, r in s.iterrows():
        if r.rho < best_rho:
            front.append(r); best_rho = r.rho
    print("\nPARETO frontier (alone desc, rho improving):"); print(pd.DataFrame(front)[["name", "alone", "rho", "add", "k", "w"]].to_string(index=False))
    print("R89_DONE")
