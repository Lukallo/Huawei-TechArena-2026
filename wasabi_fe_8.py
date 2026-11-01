"""Fresh-eyes diag 8 (Fable): slate competition on the BLEND itself. Residual over the r6_rg blend with the other
nine candidates' blend scores (max, logsumexp, mean, rank in event, gap to max) and with each family's own in-event
rank / softmax share (do the families disagree on competition?). Same residual frame as wasabi_fe_2.py.
"""
import json, time
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
import lightgbm as lgb
t0 = time.time()
T = dict(np.load("data/train.npz")); P = dict(np.load("data/pool/pool_r6_rg.npz"))
W = json.load(open("data/pool/pool_r6_rg.json"))["weights"]
R = P["va_rowidx"]; y = P["y_va"].astype(np.int8); n = len(R)
s = np.zeros(n)
for k, w in W.items():
    s += w * rankdata(P["va_" + k]) / n
z0 = norm.ppf(rankdata(s) / (n + 1))
ev = T["r_ev"][R]; u = T["e_user"][ev].astype(np.int64); del T
ue, inv = np.unique(ev, return_inverse=True); ne = len(ue)
def evstats(z):
    mx = np.full(ne, -np.inf); np.maximum.at(mx, inv, z)
    lse = np.log(np.bincount(inv, weights=np.exp(z - mx[inv]), minlength=ne)) + mx
    cnt = np.bincount(inv, minlength=ne)
    # others' logsumexp
    oth = np.log(np.maximum(np.exp(lse[inv]) - np.exp(z), 1e-300))
    o = np.lexsort((z, inv)); st = np.r_[0, np.flatnonzero(np.diff(inv[o]) != 0) + 1]; c = np.diff(np.r_[st, n])
    rk = np.empty(n); rk[o] = np.arange(n) - np.repeat(st, c)
    mean = np.bincount(inv, weights=z, minlength=ne) / cnt
    # second max for the gap
    zz = z.copy(); top = z == mx[inv]; zz[top] = -np.inf
    mx2 = np.full(ne, -np.inf); np.maximum.at(mx2, inv, zz)
    gap = np.where(top, z - mx2[inv], z - mx[inv])
    return [oth, rk, mean[inv], gap, z - lse[inv]]
zl = np.log(np.clip(np.load("data/pool/pool_r6_rg.npz")["va_rglgb"], 1e-6, 1)) if False else None
arms = {"comp": evstats(z0)}
famc = []
for k in W:
    x = P["va_" + k].astype(np.float64)
    zf = norm.ppf(rankdata(x) / (n + 1))
    st = evstats(zf); famc += [st[1], st[4]]
arms["famcomp"] = famc
fold = (u * 2654435761 % 1000003) % 2; quart = (u * 40503 % 1000033) % 4
def run(cols, seeds=(0, 1)):
    X = np.column_stack([z0] + cols).astype(np.float32); zz = np.zeros(n)
    for sd in seeds:
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=1000, bagging_fraction=0.8,
                   bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4, seed=sd)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(X[tr], y[tr], init_score=z0[tr]), 250)
            zz[te] += (mdl.predict(X[te], raw_score=True) + z0[te]) / len(seeds)
    return zz
zc = run([]); ac = AUC(y, zc)
print(f"control {ac:.5f} base {AUC(y, z0):.5f} [{time.time()-t0:.0f}s]", flush=True)
for a, cols in arms.items():
    za = run(cols); d = AUC(y, za) - ac
    dq = [AUC(y[quart == q], za[quart == q]) - AUC(y[quart == q], zc[quart == q]) for q in range(4)]
    print(f"arm {a}: {d:+.5f} (vs base {AUC(y, za) - AUC(y, z0):+.5f}) quarters {[round(v, 5) for v in dq]} [{time.time()-t0:.0f}s]", flush=True)
