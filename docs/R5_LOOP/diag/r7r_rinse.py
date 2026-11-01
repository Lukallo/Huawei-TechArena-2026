# Round 7 rinse discoverer: cheap pricing of the H1 (Russ-YANG) rinse items on cached VAL_DAY=4 predictions.
# Light (< 2 GB): the 10 families the rg greedy picked, the rg val frame (a few columns), the exposure val columns.
#  A. re-blend the picked 10: rank vs probit-z, 48 vs 96 steps, same event-half folds as r6_team_greedy.py
#  B. residuals (LightGBM over cross-fit logistic of probit(rank(base)), 4 user folds) with exposure / rg columns
#  C. proxy rglgb+exposure (OOF stack) as an 11th family in the greedy, vs controls (recalibration only, permuted users)
import time

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); D = "data"
say = lambda *a: print(f"[{time.time() - t0:4.0f}s]", *a, flush=True)
T = np.load(f"{D}/train.npz")
mR = np.load(f"{D}/ovn_Rva.npy"); keep = np.isin(mR, np.load(f"{D}/luka_v94/data/s4_Rva.npy")); R = mR[keep]
y = np.load(f"{D}/ovn_yva.npy")[keep].astype(int)
u = T["e_user"][T["r_ev"][R]].astype(np.int64)
rk = lambda s: rankdata(s) / len(s)
pz = lambda s: norm.ppf(rankdata(s) / (len(s) + 1))
F = {"tsfx24g": "pt2tsx24g_pva_bag", "mnlx_lsf_k24_seed0": "pt2lsx24g_mnlx_lsf_k24_va_seed0",
     "mnlx_tsf_k16_seed0": "pt2tsx16g_mnlx_tsf_k16_va_seed0", "mnlx_tsf_k20_seed0": "pt2tsx20g_mnlx_tsf_k20_va_seed0",
     "mnlx_warm_k12_seed0": "pt2wk12_mnlx_warm_k12_va_seed0", "tsfxw14g": "pt2wbx14g_pva_bag",
     "tsfx20g": "pt2tsx20g_pva_bag", "tsfx16g": "pt2tsx16g_pva_bag", "lsfx24g": "pt2lsx24g_pva_bag",
     "rglgb": "pt2rglgb_pva_bag"}
names = list(F); P = np.column_stack([np.load(f"{D}/{F[n]}.npy")[keep] for n in names])
XR = np.column_stack([rk(P[:, j]) for j in range(P.shape[1])]); XZ = np.column_stack([pz(P[:, j]) for j in range(P.shape[1])])
irg = names.index("rglgb")
say("loaded", {n: round(AUC(y, XR[:, j]), 5) for j, n in enumerate(names)})


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        best = max(range(X.shape[1]), key=lambda j: AUC(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[best] += 1; cur = (cur * t + X[:, best]) / (t + 1)
    return cnt


nE = len(y) // 10; rng = np.random.default_rng(0)
HALVES = []
for rep in range(2):
    h = np.repeat(rng.random(nE) < 0.5, 10); HALVES += [h, ~h]


def heldout(X, steps=48):
    out = []
    for tr in HALVES:
        w = caruana(X[tr], y[tr], steps); out.append(AUC(y[~tr], X[~tr] @ w / w.sum()))
    return np.array(out)


def cmp(tag, a, b):
    d = a - b; say(f"{tag:46s} {d.mean():+.5f} folds {np.round(d, 5)} ({(d > 0).sum()}/4)")


# ---------- A: re-blend
base_nr = heldout(np.delete(XR, irg, 1)); r48 = heldout(XR)
say(f"A held-out: no-rg {base_nr.mean():.5f}  rank48 {r48.mean():.5f}")
cmp("A rank48 with rg vs without (reproduce +0.0014)", r48, base_nr)
cmp("A probit-z 48 vs rank 48", heldout(XZ), r48)
cmp("A rank 96 steps vs 48", heldout(XR, 96), r48)
cmp("A rank 24 steps vs 48", heldout(XR, 24), r48)
w = caruana(XR, y); say("full-val weights", dict(zip(names, w.astype(int))))
# rg weight curve on the full val (how flat is the optimum? seeds help more where the share is large)
rest = XR[:, [j for j in range(len(names)) if j != irg]]; wr = caruana(rest, y); br = rest @ wr / wr.sum()
for a in (0.2, 0.25, 0.3, 0.33, 0.4, 0.45, 0.5):
    say(f"A curve: rank (1-a)*rest + a*rglgb, a={a:.2f}: {AUC(y, (1 - a) * br + a * XR[:, irg]):.5f}")

# ---------- B: residuals
fu = (u * 2654435761 % 1000003) % 4


def fit(z, Xn, rounds=300):
    out = np.zeros(len(y))
    for k in range(4):
        tr, te = fu != k, fu == k
        off = LogisticRegression(C=100).fit(z[tr, None], y[tr]).decision_function(z[:, None])
        if Xn is None:
            out[te] = off[te]; continue
        bst = lgb.train(dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000,
                             feature_fraction=0.8, lambda_l2=10, verbose=-1, num_threads=6),
                        lgb.Dataset(Xn[tr], y[tr], init_score=off[tr]), rounds)
        out[te] = bst.predict(Xn[te], raw_score=True) + off[te]
    return out


evu = np.unique(u); NU = u.max() + 1


def rep(tag, s, b):
    bs = []
    for _ in range(30):
        w_ = np.bincount(rng.choice(evu, len(evu)), minlength=NU)[u]
        bs.append(AUC(y, s, sample_weight=w_) - AUC(y, b, sample_weight=w_))
    say(f"B {tag:44s} {AUC(y, s) - AUC(y, b):+.5f} [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]")


EX = np.load(f"{D}/r5b_expo_spec_va.npy")[keep].astype(np.float32)
pu = np.random.default_rng(1).permutation(NU)
# user-permuted exposure: give each row the exposure columns of a random row of another user (same event position)
ev_first = np.flatnonzero(np.r_[True, np.diff(T["r_ev"][R]) != 0]); ue = u[ev_first]
src_ev = np.random.default_rng(2).permutation(len(ev_first))
EXp = EX.reshape(len(ev_first), 10, -1)[src_ev].reshape(len(y), -1)
# rg val-frame columns, mapped to our rows
rows = pl.read_parquet(f"{D}/rg/repo/data/rows.parquet", columns=["rowid", "clicked"])
assert (rows["clicked"].to_numpy()[R[:2000]] == T["r_click"][R[:2000]]).all(), "rows.parquet order != train order"
pos = pl.DataFrame({"rowid": rows["rowid"], "r": np.arange(rows.height)}); del rows
RGC = ["wals9_dotavg_dev", "wals8b_dot_dev", "wals8b_dot", "wals8b_dotavg_dev", "wals9_dotavg", "wals8b_dotavg",
       "wals9_dotavg_gapmax", "als10_dotavg_dev", "wals8b_hdot_dev", "als10_dotavg", "ic_all_dev", "svdi16b_dot",
       "ch_p", "ch_p_dev", "ui_noclick"]
sch = pl.read_parquet_schema(f"{D}/rg/repo/data/feat/rg4_1737676800_val_0.parquet"); RGC = [c for c in RGC if c in sch]
fr = pl.read_parquet(f"{D}/rg/repo/data/feat/rg4_1737676800_val_0.parquet", columns=["rowid"] + RGC).join(pos, on="rowid")
inv = np.full(len(T["r_click"]), -1, np.int64); inv[R] = np.arange(len(R)); ii = inv[fr["r"].to_numpy()]; ok = ii >= 0
G = np.full((len(R), len(RGC)), np.nan, np.float32); G[ii[ok]] = fr.select(RGC).to_numpy()[ok]; del fr, pos, inv; say("rg cols", RGC, "nan share", np.isnan(G).mean().round(4))

zrg, zkl, zte = pz(P[:, irg]), pz(np.load(f"{D}/r6_kl24_va.npy")), pz(np.load(f"{D}/r6_rg_va.npy"))
b_rg, b_te = fit(zrg, None), fit(zte, None)
say(f"B bases: rglgb {AUC(y, b_rg):.5f}  r6_rg team {AUC(y, b_te):.5f}")
s_rgx = fit(zrg, EX); rep("over rglgb: + exposure (R3 standalone)", s_rgx, b_rg)
s_rgxp = fit(zrg, EXp); rep("over rglgb: + permuted exposure (null)", s_rgxp, b_rg)
rep("over r6_rg team: + exposure", fit(zte, EX), b_te)
rep("over r6_rg team: + rg frame cols (R4 proxy)", fit(zte, G), b_te)
rep("over r6_rg team: + permuted exposure (null)", fit(zte, EXp), b_te)

# ---------- C: proxy rglgb-x as an extra family
for tag, s in (("proxy rglgb+expo", s_rgx), ("control rglgb recal", b_rg), ("control rglgb+perm expo", s_rgxp)):
    X2 = np.c_[XR, rk(s)]
    cmp(f"C greedy + {tag} vs current 10", heldout(X2), r48)
    w2 = caruana(X2, y); say(f"   weights rglgb {int(w2[irg])}, new {int(w2[-1])}")
say("done")
