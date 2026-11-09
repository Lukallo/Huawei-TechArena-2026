#!/usr/bin/env python3
"""box3 residual mining pre-test: is there cheap raw signal the kept blend misses?

Arm A: LightGBM on pool-only features (kept-blend score, its within-event rank / gap to max / event logsumexp).
Arm B: arm A + ~35 raw leak-free features (item / user / user x item counts before the VAL_DAY=4 cutoff C4, slate
composition, timing). Both cross-fitted on the gate's 4 event folds of the r6_rg pool val rows (VAL_DAY=4 first events).
B - A = what raw features add beyond re-shaping the blend. Importances in B say where.
  python box/box3_resmine.py [base.npy]      (base = kept-blend val scores in pool row order; built if missing)
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

t0 = time.time()
C4 = 1737676800
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"].astype(np.int32)
e_ts, e_user, h_off, h_item, h_ts = T["e_ts"], T["e_user"], T["h_off"], T["h_item"], T["h_ts"]
NI = int(max(r_item.max(), E["r_item"].max())) + 1; NU = int(max(r_user.max(), E["r_user"].max())) + 1
ev_of = r_ev[vri]
fold = (ev_of.astype(np.int64) * np.int64(2654435761) % 2**32) % 4

# ---- base score: kept blend (gate.py), cached
base_path = sys.argv[1] if len(sys.argv) > 1 else "box/work/box3/base_kept_va.npy"
if not os.path.exists(base_path):
    os.makedirs(os.path.dirname(base_path), exist_ok=True)
    sys.argv = ["gate.py", "show"]; g = {}
    exec(open("box/gate.py").read().split("if a.cmd")[0], g)
    np.save(base_path, g["blend"](g["pool"]("va")))
base = np.load(base_path); print(f"base AUC {roc_auc_score(y, base):.5f}  [{time.time()-t0:.0f}s]", flush=True)

# ---- pre-C4 aggregates
pre = e_ts[r_ev] < C4
ri, ru, rc, rev = r_item[pre], r_user[pre], r_click[pre], r_ev[pre]
ev_click = np.bincount(r_ev, weights=r_click, minlength=len(e_ts)) > 0
nce = ~ev_click[rev]                                   # row of a no-click event
i_imp = np.bincount(ri, minlength=NI); i_clk = np.bincount(ri, weights=rc, minlength=NI)
i_imp_nc = np.bincount(ri, weights=nce, minlength=NI)
u_imp = np.bincount(ru, minlength=NU); u_clk = np.bincount(ru, weights=rc, minlength=NU)
pe = e_ts < C4
u_ev = np.bincount(e_user[pe], minlength=NU); u_hc = np.bincount(e_user[pe], weights=ev_click[pe], minlength=NU)
u_last = np.full(NU, -1, np.int64); np.maximum.at(u_last, e_user[pe], e_ts[pe])
# history clicks before C4 (train + eval histories), unique (user, item, ts)
hu = np.concatenate([np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))])
hi = np.concatenate([h_item, E["h_item"]]); ht = np.concatenate([h_ts, E["h_ts"]])
m = ht < C4
H = pd.DataFrame({"u": hu[m], "i": hi[m], "t": ht[m]}).drop_duplicates()
i_hclk = np.bincount(H.i.values, minlength=NI)
i_hclk_warm = np.bincount(H.i.values[H.t.values < 1737331200], minlength=NI)
i_users = np.bincount(H.drop_duplicates(["u", "i"]).i.values, minlength=NI)
u_hclk = np.bincount(H.u.values, minlength=NU)
# audience: mean has-click rate of the users an item is shown to (pre-C4)
cu = (u_hc + 0.638 * 5) / (u_ev + 5)
i_aud = np.bincount(ri, weights=cu[ru], minlength=NI) / np.maximum(i_imp, 1)
# user x item shown / clicked before
key_pre = ru.astype(np.int64) * NI + ri
ui_imp = pd.Series(key_pre).value_counts()
ui_clk = pd.Series(H.u.values.astype(np.int64) * NI + H.i.values).value_counts()
print(f"aggregates [{time.time()-t0:.0f}s]", flush=True)

# ---- per val row
vi, vu, ve = r_item[vri], r_user[vri], ev_of
k = vu.astype(np.int64) * NI + vi
F = pd.DataFrame({"e": ve})
F["i_imp"] = i_imp[vi]; F["i_clk"] = i_clk[vi]; F["i_ctr"] = (i_clk[vi] + 0.0629 * 20) / (i_imp[vi] + 20)
F["i_nc_share"] = i_imp_nc[vi] / np.maximum(i_imp[vi], 1)
F["i_hclk"] = i_hclk[vi]; F["i_hclk_warm"] = i_hclk_warm[vi]; F["i_users"] = i_users[vi]
F["i_hclk_per_imp"] = i_hclk[vi] / np.maximum(i_imp[vi], 1); F["i_aud"] = i_aud[vi]
F["u_imp"] = u_imp[vu]; F["u_clk"] = u_clk[vu]; F["u_ev"] = u_ev[vu]; F["u_cu"] = cu[vu]; F["u_hclk"] = u_hclk[vu]
F["ui_imp"] = ui_imp.reindex(k).fillna(0).values; F["ui_clk"] = ui_clk.reindex(k).fillna(0).values
et = e_ts[ve]; F["delay_h"] = (et - C4) / 3600; F["tb"] = T["e_tb"][ve]; F["dt"] = T["e_dt"][ve]
F["gap_last_ev_h"] = np.where(u_last[vu] > 0, (et - u_last[vu]) / 3600, -1)
hl = (h_off[ve + 1] - h_off[ve]); F["h_len"] = hl
last_h = np.where(hl > 0, h_ts[np.maximum(h_off[ve + 1] - 1, 0)], 0); F["since_hclk_h"] = np.where(hl > 0, (et - last_h) / 3600, -1)
# in-history count of the candidate in this event's history
inh = np.zeros(len(vri), np.int32)
hs = pd.DataFrame({"e": np.repeat(np.arange(len(e_ts)), np.diff(h_off)), "i": h_item})
uv = np.unique(ve); hs = hs[np.isin(hs.e.values, uv)]
cnt = hs.groupby(["e", "i"]).size()
F["in_hist"] = cnt.reindex(pd.MultiIndex.from_arrays([ve, vi])).fillna(0).values
F["h_distinct"] = hs.groupby("e").i.nunique().reindex(ve).fillna(0).values
# slate composition
g = F.groupby("e")
for c in ["i_ctr", "i_hclk", "ui_imp", "i_aud"]:
    F[f"{c}_rk"] = g[c].rank(pct=True); F[f"{c}_dmax"] = F[c] - g[c].transform("max"); F[f"{c}_emean"] = g[c].transform("mean")
F["n_rep"] = g["in_hist"].transform(lambda s: (s > 0).sum()); F["n_seen"] = g["ui_imp"].transform(lambda s: (s > 0).sum())
# pool-derived
F["p"] = base; F["p_rk"] = g["p"].rank(pct=True) if False else F.groupby("e")["p"].rank(pct=True)
F["p_dmax"] = F.p - F.groupby("e").p.transform("max"); F["p_emean"] = F.groupby("e").p.transform("mean")
lp = np.log(np.clip(base, 1e-6, 1)); F["p_lse"] = pd.Series(np.exp(lp)).groupby(ve).transform("sum").values
print(f"features {F.shape} [{time.time()-t0:.0f}s]", flush=True)

A_cols = ["p", "p_rk", "p_dmax", "p_emean", "p_lse"]
B_cols = [c for c in F.columns if c != "e"]
P = dict(objective="binary", learning_rate=float(os.environ.get('LR',0.01)), num_leaves=31, min_data_in_leaf=400, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=int(os.environ.get("NT", 48)), verbose=-1)


from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
zb = norm.ppf((pd.Series(base).rank().values - 0.5) / len(base))
ZB = np.c_[zb, zb ** 2, F.p_dmax.values, np.log(F.p_lse.values)]


def cv(cols, rounds=int(os.environ.get("ROUNDS", 300))):
    oof = np.zeros(len(y)); imp = np.zeros(max(len(cols), 1))
    for f in range(4):
        tr, te = fold != f, fold == f
        lr = LogisticRegression(C=100, max_iter=500).fit(ZB[tr], y[tr])
        i_tr, i_te = lr.decision_function(ZB[tr]), lr.decision_function(ZB[te])
        if not cols:
            oof[te] = i_te; continue
        b = lgb.train(P, lgb.Dataset(F.loc[tr, cols].values, y[tr], init_score=i_tr), rounds)
        oof[te] = i_te + b.predict(F.loc[te, cols].values, raw_score=True); imp += b.feature_importance("gain")
    return oof, imp


fa = lambda p: np.array([roc_auc_score(y[fold == f], p[fold == f]) for f in range(4)])
o0, _ = cv([]); oa, _ = cv(A_cols); ob, ib = cv(B_cols)
print(f"calib  {roc_auc_score(y, o0):.5f} folds {np.round(fa(o0), 5)}")
print(f"base   {roc_auc_score(y, base):.5f} folds {np.round(fa(base), 5)}")
print(f"arm A  {roc_auc_score(y, oa):.5f} folds {np.round(fa(oa), 5)}")
print(f"arm B  {roc_auc_score(y, ob):.5f} folds {np.round(fa(ob), 5)}")
print(f"B - A  {roc_auc_score(y, ob) - roc_auc_score(y, oa):+.5f} folds {np.round(fa(ob) - fa(oa), 5)}")
print(f"A - base {roc_auc_score(y, oa) - roc_auc_score(y, base):+.5f}")
for c, v in sorted(zip(B_cols, ib), key=lambda t: -t[1])[:25]:
    print(f"  {c:16s} {v / ib.sum():.4f}")
np.save("box/work/box3/resmine_oof_B.npy", ob); np.save("box/work/box3/resmine_oof_A.npy", oa)
print(f"done [{time.time()-t0:.0f}s]")
