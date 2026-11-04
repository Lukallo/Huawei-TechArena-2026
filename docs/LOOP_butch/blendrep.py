"""butch: val-side rebuild of combo14a-type blends (box2_combo_va.py logic, local paths), fast exact Caruana.
  from blendrep import X, names, caruana, bag, score"""
import json, os, numpy as np, pandas as pd
from scipy.stats import rankdata
from scipy.special import ndtri
Z = np.load("/root/w/repo/adx/pool_rg/pool_r6_rg.npz"); W = json.load(open("/root/w/repo/adx/pool_rg/pool_r6_rg.json"))["weights"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; n = len(y)
nrm = lambda x: rankdata(x) / len(x)
plan = pd.read_csv("/root/w/mem/plan.tsv", sep="\t", header=None, names=["fam", "field", "md5", "file"])
kept = json.load(open("/root/w/dl/c14a/kept.json"))
cols = {k: nrm(Z[f"va_{k}"]) for k in W}
for f in kept:
    p = plan[plan.fam == f["name"]].set_index("field")["file"]
    v = np.load("/root/w/mem/" + p["val"]).ravel(); r = np.load("/root/w/mem/" + p["val_rows"])
    pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values; cols[f["name"]] = nrm(v[pos.astype(int)])
names = list(cols); X = np.column_stack([cols[k] for k in names])
R = np.load("/root/w/dl/c14a/a2parts/a1terms_va.npy"); J = np.load("/root/w/dl/c14a/a2parts/j14cen_va.npy")
def auc(s, yy):
    o = np.argsort(s, kind="mergesort"); ss = s[o]; yo = yy[o]
    st = np.r_[True, ss[1:] != ss[:-1]]; gid = np.cumsum(st) - 1
    npos = np.bincount(gid, yo); nneg = np.bincount(gid, 1 - yo); cn = np.cumsum(nneg) - nneg
    return ((cn + 0.5 * nneg) * npos).sum() / (npos.sum() * nneg.sum())
def caruana(Xs, yy, steps=48):
    cnt = np.zeros(Xs.shape[1]); cur = np.zeros(len(Xs)); yy = yy.astype(float)
    for t in range(steps):
        a = [auc((cur * t + Xs[:, j]) / (t + 1), yy) for j in range(Xs.shape[1])]
        j = int(np.argmax(a)); cnt[j] += 1; cur = (cur * t + Xs[:, j]) / (t + 1)
    return cnt
evr = np.arange(n)[::10]
def half_mask(seed, sub=None):
    r = np.random.default_rng(seed).random(len(evr)) < 0.5
    m = np.zeros(n, bool); m[np.repeat(evr[r], 10) + np.tile(np.arange(10), r.sum())] = True
    return m if sub is None else (m & sub)
def wblend(Xs, w):
    acc = np.zeros(len(Xs))
    for j in range(Xs.shape[1]):
        if w[j]: acc = acc + float(w[j]) * Xs[:, j]
    return acc / float(np.sum(w))
def score(w, rows=None):
    Xs = X if rows is None else X[rows]; m = len(Xs)
    return ndtri(rankdata(wblend(Xs, w)) / (m + 1)) + (R if rows is None else R[rows]) + 0.105 * (J if rows is None else J[rows])
