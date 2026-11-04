#!/usr/bin/env python3
"""vincent R176 (pre-registered 17:2x): SEGMENT-WISE blend weights by h_len bucket {0-2, 3-5, 6+}; 0-2 bucket restricted to
P5's top-8 members (shipped count, ties by manifest order). CONTROL = one Caruana-48 per house train half; ARM = Caruana-48 per
bucket; score = probit(rank(blend)) + P5 non-blend, held-out half. Cost = event-shuffle of bucket labels (2 perms)."""
import json, os, sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
from multiprocessing.pool import ThreadPool
TP = ThreadPool(4); STEPS = int(os.environ.get("STEPS", 48)); B = 1000
L = lambda p: np.load(p).astype(np.float64).ravel(); y = G.y; N = len(y)
X = np.load("vin/r170/box3_r170_X_c4.npy").astype(np.float64); K = X.shape[1]; P = np.column_stack([G.pr(X[:, j]) for j in range(K)])
NB = L("vin/r170/box3_P5_nonblend_va.npy"); DW = L("vin/out/vincent_delayw_va.npy")
cols = json.load(open("vin/r170/box3_r170_X_columns.json")); cols = cols["columns"] if isinstance(cols, dict) else cols
TOP8 = ["rglgb", "tsfx16g", "box5_r18_k20g6", "l15_l14xm", "box2_l15_l14hg6", "box2_j18g6x", "box3_i2c_r18gb1_g6s4", "box4_k24g6"]
CAND = {0: np.array([cols.index(c) for c in TOP8]), 1: np.arange(K), 2: np.arange(K)}
T = np.load("data/train.npz"); vev = T["r_ev"][G.Z["va_rowidx"]][::10]
be = np.digitize(np.diff(T["h_off"])[vev], [3, 6]); BUCK = np.repeat(be, 10)
HV = np.repeat((T["e_ts"][vev] - 1737676800) / 3600.0, 10); DAYV = (HV // 24).astype(int)
_E = np.load("data/eval.npz"); ESH = np.bincount(((_E["e_ts"] - 1737936000) // 86400).astype(int), minlength=7) / len(_E["e_ts"])
print(f"buckets 0-2 / 3-5 / 6+ event shares {' '.join(f'{np.mean(be == b):.3f}' for b in range(3))}; cold candidates {TOP8}", flush=True)
def caruana(Pm, yy, cand):
    c = np.zeros(K); cur = np.zeros(len(yy))
    for _ in range(STEPS):
        sc = TP.map(lambda j: AUC(yy, cur + Pm[:, j]), cand); b = cand[int(np.argmax(sc))]; c[b] += 1; cur = cur + Pm[:, b]
    return c
def arm(tr, buck):
    blend = np.zeros(N); cs = []
    for g in range(3):
        rows = tr & (buck == g); c = caruana(P[rows], y[rows], CAND[g]); cs.append(c); blend[buck == g] = (P @ c)[buck == g]
    return G.pr(blend) + NB, cs
wd = lambda a, b, idx, w=None: AUC(y[idx], a[idx], sample_weight=None if w is None else w[idx]) - AUC(y[idx], b[idx], sample_weight=None if w is None else w[idx])
res = []; rng = np.random.default_rng(5); perms = [np.repeat(rng.permutation(be), 10) for _ in range(2)]
for k, tr in enumerate(G.SPL):
    te = ~tr; cC = caruana(P[tr], y[tr], np.arange(K)); sC = G.pr(P @ cC) + NB
    sA, cs = arm(tr, BUCK); shuf = [wd(arm(tr, p)[0], sC, te) for p in perms]
    r = dict(std=wd(sA, sC, te), dw=wd(sA, sC, te, DW), bk=[wd(sA, sC, te & (BUCK == g)) for g in range(3)], day=[wd(sA, sC, te & (DAYV == q)) for q in (0, 1, 2)],
             shuf=np.mean(shuf), sA=sA, sC=sC)
    res.append(r)
    print(f"half {k}: std {r['std']*1e6:+.1f} | DW {r['dw']*1e6:+.1f} | shuffle {r['shuf']*1e6:+.1f} e-6 | buckets 0-2 {r['bk'][0]*1e6:+.1f} 3-5 {r['bk'][1]*1e6:+.1f} 6+ {r['bk'][2]*1e6:+.1f} | cold counts "
          + ", ".join(f"{cols[j]}:{int(cs[0][j])}" for j in np.where(cs[0] > 0)[0]), flush=True)
def boot(w):
    rg = np.random.default_rng(1); bd = np.zeros(B)
    for k in (2, 3):
        te = np.where(~G.SPL[k])[0]; ev = np.unique(te // 10); a, b = res[k]["sA"], res[k]["sC"]
        for i in range(B):
            e = rg.choice(ev, len(ev)); idx = (e[:, None] * 10 + np.arange(10)).ravel(); bd[i] += 0.5 * wd(a, b, idx, w)
    return (bd > 0).mean(), np.percentile(bd, 10)
for nm, key, w in (("STANDARD", "std", None), ("DELAY-W", "dw", DW)):
    v = np.array([r[key] for r in res]); Pp, q = boot(w)
    print(f"R176 vincent {nm}: select [{v[0]*1e6:+.1f} {v[1]*1e6:+.1f}] / confirm [{v[2]*1e6:+.1f} {v[3]*1e6:+.1f}]e-6, mean {v.mean():+.7f}, per-half P {Pp:.3f}, p10 {q:+.7f}", flush=True)
sh = np.array([r["shuf"] for r in res]); v = np.array([r["std"] for r in res])
bm = np.array([r["bk"] for r in res]).mean(0); dm = np.array([r["day"] for r in res]).mean(0)
nev = np.array([(DAYV[::10] == q).sum() for q in (0, 1, 2)]); sl, ic = np.polyfit([0, 1, 2], dm, 1, w=np.sqrt(nev)); ext = sum(ESH[q] * (ic + sl * q) for q in range(7))
print(f"R176 vincent shuffle cost mean {sh.mean():+.7f} -> NET std {v.mean() - sh.mean():+.7f} (confirm {v[2:].mean() - sh[2:].mean():+.7f}) | per bucket 0-2 {bm[0]*1e6:+.1f} 3-5 {bm[1]*1e6:+.1f} 6+ {bm[2]*1e6:+.1f} e-6 | per day d0 {dm[0]*1e6:+.1f} d1 {dm[1]*1e6:+.1f} d2 {dm[2]*1e6:+.1f} -> extrapolated eval mix {ext:+.7f}")
