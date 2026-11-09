#!/usr/bin/env python3
"""box2 R76: context-aware stacker over combo13s (laptop 3 Nov 17:57).

Honest nested on the house halves (gate.py: default_rng(0), 2 reps x 2 event halves). Per split, fit on the TRAIN half only:
  BASE   = combo13s recipe refit: Caruana-48 on the 28 pool+kept columns -> probit(rank(blend)) + R + 0.105 J (box2_combo.py a2 form)
  S1     = stacker alone: LightGBM (shallow, regularised) on 28 member probit ranks + R + J + context
  S2     = rank average of S1 and BASE (0.5 / 0.5, and the train-half-picked weight)
  S3     = residual stacker: init_score = logistic calibration of BASE (train half), boosted on members + context
  S4     = residual stacker on context + member-sd only (no member columns): does context alone re-weight anything?
Early stopping on an inner 20 % event split of the train half; scored on the test half. Bar: +0.00010 (4/4) over BASE.
Context: h_len, user pre-cut impressions / events / click-event rate, item pre-cut clicks / impressions, hours since cut,
repeat flag (candidate in own history), slate repeats, member rank sd (18 kept), event mean of member sd.
"""
import importlib.util
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
KEPT = sys.argv[1] if len(sys.argv) > 1 else "box/work/box2_kept_combo13s.json"
NT = int(os.environ.get("NT", 48))
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
G.kept = json.load(open(KEPT)); Sv = G.pool("va"); names = list(Sv)
y = G.y.astype(int); vri = G.vri.astype(np.int64); N = len(y); E = N // 10
X = np.column_stack([Sv[n][0] for n in names]).astype(np.float64)
Pr = norm.ppf(np.column_stack([rankdata(X[:, j]) / (N + 1) for j in range(X.shape[1])]))
A2 = "../fm2/a2parts"; R = np.load(f"{A2}/a1terms_va.npy"); J = np.load(f"{A2}/j14cen_va.npy")
say(f"rows {N:,}, events {E:,}, columns {len(names)} ({len(G.kept)} kept)")

# ---- context features
T = np.load("data/train.npz"); T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts, e_user, h_off, h_item = T["e_ts"], T["e_user"].astype(np.int64), T["h_off"], T["h_item"].astype(np.int64)
r_ts = e_ts[r_ev]; pre = r_ts < C4; NU = int(max(r_user.max(), e_user.max())) + 1; NI = int(r_item.max()) + 1
ev = r_ev[vri]; u = r_user[vri]; it = r_item[vri]
assert (ev.reshape(E, 10) == ev.reshape(E, 10)[:, :1]).all()
evp = np.unique(r_ev[pre]); has = np.zeros(len(e_ts), bool); has[r_ev[r_click == 1]] = True
u_imp = np.bincount(r_user[pre], minlength=NU)[u]
u_ev = np.bincount(e_user[evp], minlength=NU)[u]; u_cev = np.bincount(e_user[evp], weights=has[evp], minlength=NU)[u]
i_clk = np.bincount(r_item[pre & (r_click == 1)], minlength=NI)[it]; i_imp = np.bincount(r_item[pre], minlength=NI)[it]
oe = ev[::10]; hlen = np.repeat(np.diff(h_off)[oe], 10)
inh = np.zeros(N, bool)
for k, e in enumerate(oe):
    hs = h_item[h_off[e]:h_off[e + 1]]
    if len(hs):
        inh[k * 10:(k + 1) * 10] = np.isin(it[k * 10:(k + 1) * 10], hs)
kn = [f["name"] for f in G.kept]
Mk = np.column_stack([rankdata(Sv[n][0]) / N for n in kn]); msd = Mk.std(1)
CTX = np.column_stack([hlen, np.log1p(u_imp), u_ev, (u_cev + 1) / (u_ev + 2), np.log1p(i_clk), np.log1p(i_imp),
                       np.repeat((e_ts[oe] - C4) / 3600, 10), inh, np.repeat(inh.reshape(E, 10).sum(1), 10), msd,
                       np.repeat(msd.reshape(E, 10).mean(1), 10)])
ctx_names = ["h_len", "u_imp", "u_ev", "u_clkrate", "i_clk", "i_imp", "hrs_cut", "repeat", "slate_rep", "msd", "ev_msd"]
FEAT = np.column_stack([Pr, R, J, CTX]).astype(np.float32); fnames = names + ["R", "J"] + ctx_names
FCTX = np.column_stack([CTX, R, J]).astype(np.float32)
say("features built:", FEAT.shape)


def wblend(Xm, w):
    acc = np.zeros(len(Xm), np.float64)
    for j in range(Xm.shape[1]):
        if w[j]:
            acc = acc + float(w[j]) * Xm[:, j]
    return acc / float(np.sum(w))


def caruana(Xm, yy, steps=48):
    cnt = np.zeros(Xm.shape[1]); cur = np.zeros(len(Xm))
    for t in range(steps):
        j = max(range(Xm.shape[1]), key=lambda j: AUC(yy, (cur * t + Xm[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + Xm[:, j]) / (t + 1)
    return cnt


PRM = dict(objective="binary", learning_rate=0.03, num_leaves=7, max_depth=3, min_data_in_leaf=2000, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=50, verbose=-1, num_threads=NT, seed=0)


def fit(Xf, yy, tr, init=None, rounds=2000):
    """train on tr minus an inner 20 % event split (early stopping), return booster"""
    evs = np.flatnonzero(tr)[::10]; inner = np.zeros(N, bool)
    pick = np.random.default_rng(7).random(len(evs)) < 0.2
    inner[(evs[pick][:, None] + np.arange(10)).ravel()] = True
    fi = tr & ~inner
    dtr = lgb.Dataset(Xf[fi], yy[fi], init_score=None if init is None else init[fi])
    dva = lgb.Dataset(Xf[inner], yy[inner], init_score=None if init is None else init[inner], reference=dtr)
    return lgb.train(PRM, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])


rng = np.random.default_rng(0); splits = []
for rep in range(2):
    half = np.repeat(rng.random(E) < 0.5, 10); splits += [half, ~half]
res = {k: [] for k in ("BASE", "S1", "S2_50", "S2_pick", "S3", "S4")}; info = []
for si, tr in enumerate(splits):
    te = ~tr
    w = caruana(Pr[tr], y[tr]) if os.environ.get("CSPACE") == "probit" else caruana(X[tr], y[tr])
    b = wblend(X, w); base = norm.ppf(rankdata(b) / (N + 1)) + R + 0.105 * J
    a_base = AUC(y[te], base[te]); res["BASE"].append(a_base)
    m1 = fit(FEAT, y, tr); s1 = m1.predict(FEAT, raw_score=True)
    res["S1"].append(AUC(y[te], s1[te]))
    rk = lambda v: rankdata(v) / N
    res["S2_50"].append(AUC(y[te], 0.5 * rk(s1)[te] + 0.5 * rk(base)[te]))
    wbest = max((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7), key=lambda a: AUC(y[tr], a * rk(s1)[tr] + (1 - a) * rk(base)[tr]))
    res["S2_pick"].append(AUC(y[te], wbest * rk(s1)[te] + (1 - wbest) * rk(base)[te]))
    lr = LogisticRegression(C=1e6, max_iter=300).fit(base[tr, None], y[tr]); init = lr.decision_function(base[:, None])
    m3 = fit(FEAT, y, tr, init=init); s3 = init + m3.predict(FEAT, raw_score=True)
    res["S3"].append(AUC(y[te], s3[te]))
    m4 = fit(FCTX, y, tr, init=init); s4 = init + m4.predict(FCTX, raw_score=True)
    res["S4"].append(AUC(y[te], s4[te]))
    info.append(dict(split=si, w_s1=wbest, it1=m1.best_iteration, it3=m3.best_iteration, it4=m4.best_iteration))
    say(f"split {si}: BASE {a_base:.5f} | S1 {res['S1'][-1] - a_base:+.5f} (it {m1.best_iteration}) | S2_50 {res['S2_50'][-1] - a_base:+.5f}"
        f" | S2_pick(w {wbest}) {res['S2_pick'][-1] - a_base:+.5f} | S3 {res['S3'][-1] - a_base:+.5f} (it {m3.best_iteration})"
        f" | S4 {res['S4'][-1] - a_base:+.5f} (it {m4.best_iteration})")
    if si == 0:
        g = m3.feature_importance("gain"); o = np.argsort(-g)[:15]
        say("S3 top gain: " + ", ".join(f"{fnames[k]} {g[k] / g.sum():.2f}" for k in o))
b0 = np.array(res["BASE"])
for k in ("S1", "S2_50", "S2_pick", "S3", "S4"):
    d = np.array(res[k]) - b0
    print(f"R76 {k:8s} over combo13s-refit: {d.mean():+.5f} folds {np.round(d, 5).tolist()} ({int((d > 0).sum())}/4)"
          f"{'  PASS' if d.mean() >= 1e-4 and (d > 0).all() else ''}", flush=True)
print(f"BASE (combo13s refit, honest) AUC mean {b0.mean():.5f}"); say("R76_OK")
