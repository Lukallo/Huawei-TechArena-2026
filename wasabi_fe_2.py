"""Fresh-eyes diag 2 (Fable): residual probes over the r6_rg board blend on VAL_DAY=4 (479,090 greedy-kept rows).
Base = probit(rank(r6_rg blend rebuilt from data/pool/pool_r6_rg.npz)). Each arm = a few label-free-at-val columns
(labels / impressions strictly before C = 24 Jan, plus the row's own slate and its own history). LightGBM with
init_score = base, 2-fold by user; control arm has the base score only. Reports global AUC delta vs control and per
user-hash quarter.
Arms:
  rep   repeat window split: clicks of (u,i) inside the event's own 20-history vs older known clicks (out of window)
  fat   fatigue: prior impressions of (u,i) before C, prior non-clicked impressions, shown in the user's last event,
        hours since (u,i) last shown
  tb    user x time-bucket: user's pre-C has-click rate in this bucket minus overall, share of events in this bucket
  ses   session: has-click of the user's last pre-C event, hours since it
"""
import sys
import time

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time()
T0, DAY = 1737331200, 86400
C = T0 + 4 * DAY
T = np.load("data/train.npz")
P = np.load("data/pool/pool_r6_rg.npz")
import json
W = json.load(open("data/pool/pool_r6_rg.json"))["weights"]
R = P["va_rowidx"]; y = P["y_va"].astype(np.int8)
r_ev = T["r_ev"]; r_item = T["r_item"]; r_click = T["r_click"]
e_user = T["e_user"]; e_ts = T["e_ts"]; e_tb = T["e_tb"]; h_off = T["h_off"]; h_item = T["h_item"]; h_ts = T["h_ts"]
assert (r_click[R] == y).all()
n = len(R)
s = np.zeros(n)
for k, w in W.items():
    s += w * rankdata(P["va_" + k]) / n
z0 = norm.ppf(rankdata(s) / (n + 1))
print(f"rows {n:,}  blend AUC {AUC(y, z0):.5f}  [{time.time()-t0:.0f}s]", flush=True)

NI = 50000
vev = r_ev[R]; vu = e_user[vev].astype(np.int64); vi = r_item[R].astype(np.int64); vts = e_ts[vev]; vtb = e_tb[vev]
assert (vts >= C).all()
key_v = vu * NI + vi

# ---- pre-C rows
pre_rows = np.flatnonzero(e_ts[r_ev] < C)
pu = e_user[r_ev[pre_rows]].astype(np.int64); pi = r_item[pre_rows].astype(np.int64)
pk = pu * NI + pi; pc = r_click[pre_rows].astype(np.int64); pts = e_ts[r_ev[pre_rows]]
o = np.argsort(pk, kind="stable"); pk_s = pk[o]
uk, st, cnt = np.unique(pk_s, return_index=True, return_counts=True)
clk = np.add.reduceat(pc[o], st)
lastts = np.maximum.reduceat(pts[o], st)


def look(arr, default=0):
    j = np.searchsorted(uk, key_v); j = np.minimum(j, len(uk) - 1); hit = uk[j] == key_v
    out = np.full(n, default, dtype=float); out[hit] = arr[j[hit]]; return out


n_imp = look(cnt); n_clk_tr = look(clk); last_sh = look(lastts, default=np.nan)
hrs_sh = np.where(np.isfinite(last_sh), (vts - last_sh) / 3600.0, 1e4)
print(f"pre-C rows {len(pre_rows):,}; val rows previously shown {np.mean(n_imp>0):.4f}  [{time.time()-t0:.0f}s]", flush=True)

# warm-up clicks from each user's earliest event history (ts < T0)
NU = int(np.load("data/meta.npz")["n_users"])
oe = np.lexsort((e_ts, e_user)); first = oe[np.r_[True, e_user[oe][1:] != e_user[oe][:-1]]]
wk = []
for e in first:
    a, b = h_off[e], h_off[e + 1]
    if b > a:
        m = h_ts[a:b] < T0
        wk.append(int(e_user[e]) * NI + h_item[a:b][m].astype(np.int64))
wk = np.concatenate(wk); wku, wkc = np.unique(wk, return_counts=True)
j = np.minimum(np.searchsorted(wku, key_v), len(wku) - 1); hit = wku[j] == key_v
n_clk_wu = np.where(hit, wkc[j], 0).astype(float)
n_tot = n_clk_tr + n_clk_wu
# in-window: occurrences of the item in the row's own history
in_win = np.zeros(n)
uev, inv = np.unique(vev, return_inverse=True)
for k_ev, e in enumerate(uev):
    pass
hist_len = (h_off[vev + 1] - h_off[vev]).astype(float)
# vectorised: build (event,item) keys of history entries for val events
lens = h_off[uev + 1] - h_off[uev]
idx = np.concatenate([np.arange(h_off[e], h_off[e + 1]) for e in uev])
hk = np.repeat(uev.astype(np.int64), lens) * NI + h_item[idx].astype(np.int64)
hku, hkc = np.unique(hk, return_counts=True)
qk = vev.astype(np.int64) * NI + vi
j = np.minimum(np.searchsorted(hku, qk), len(hku) - 1); hit = hku[j] == qk
in_win = np.where(hit, hkc[j], 0).astype(float)
out_win = np.maximum(n_tot - in_win, 0)
print(f"in_win>0 {np.mean(in_win>0):.4f}  out_win>0 {np.mean(out_win>0):.4f}  both {np.mean((in_win>0)&(out_win>0)):.4f}  "
      f"out-only {np.mean((in_win==0)&(out_win>0)):.4f}  [{time.time()-t0:.0f}s]", flush=True)
for nm, m in [("no repeat", (in_win == 0) & (out_win == 0)), ("in-window", in_win > 0), ("out-only", (in_win == 0) & (out_win > 0))]:
    print(f"   {nm:10s} n {m.sum():7d} ctr {y[m].mean():.4f} mean z0 {z0[m].mean():+.3f}")
# CTR at matched z0 for out-only vs none
m_out = (in_win == 0) & (out_win > 0); m_no = (in_win == 0) & (out_win == 0)
qs = np.quantile(z0[m_out], [0, .2, .4, .6, .8, 1]) if m_out.sum() > 50 else []
for a, b in zip(qs[:-1], qs[1:]):
    mo = m_out & (z0 >= a) & (z0 <= b); mn = m_no & (z0 >= a) & (z0 <= b)
    print(f"   z0 [{a:+.2f},{b:+.2f}] out-only ctr {y[mo].mean():.4f} (n {mo.sum()})  no-repeat ctr {y[mn].mean():.4f} (n {mn.sum()})")
# also for heavy users: in-window repeat with 1 occurrence vs out-of-window, matched z0
# ---- fatigue
# shown in user's last pre-C event
pre_ev = np.flatnonzero(e_ts < C)
lu = e_user[pre_ev]; ol = np.lexsort((e_ts[pre_ev], lu)); lastev = np.full(NU, -1)
lastev[lu[ol]] = pre_ev[ol]  # later overwrite -> last
le = lastev[vu]
# rows of the last event
evrow_start = np.searchsorted(r_ev, np.arange(len(e_ts)))  # rows contiguous & sorted by event? check
sorted_ok = np.all(np.diff(r_ev) >= 0)
print("rows sorted by event:", sorted_ok)
if sorted_ok:
    lk = []
    for e in np.unique(le[le >= 0]):
        a = evrow_start[e]; lk.append(e * NI + r_item[a:a + 10].astype(np.int64))
    lk = np.unique(np.concatenate(lk))
    qk2 = np.where(le >= 0, le.astype(np.int64) * NI + vi, -1)
    j = np.minimum(np.searchsorted(lk, qk2), len(lk) - 1); in_last = (lk[j] == qk2).astype(float)
else:
    in_last = np.zeros(n)
evclk = np.bincount(r_ev, weights=r_click, minlength=len(e_ts)) > 0
last_hc = np.where(le >= 0, evclk[np.maximum(le, 0)], np.nan).astype(float)
last_gap = np.where(le >= 0, (vts - e_ts[np.maximum(le, 0)]) / 3600.0, np.nan)
noclk_imp = n_imp - n_clk_tr
# ---- time bucket
cnt_tb = np.zeros((NU, 4)); hc_tb = np.zeros((NU, 4))
np.add.at(cnt_tb, (e_user[pre_ev], e_tb[pre_ev]), 1); np.add.at(hc_tb, (e_user[pre_ev], e_tb[pre_ev]), evclk[pre_ev])
ncu = cnt_tb.sum(1); hcu = hc_tb.sum(1)
g = (hcu.sum() + 1) / (ncu.sum() + 1)
r_all = (hcu + 5 * g) / (ncu + 5)
r_b = (hc_tb + 5 * r_all[:, None]) / (cnt_tb + 5)
tb_diff = r_b[vu, vtb] - r_all[vu]; tb_share = cnt_tb[vu, vtb] / np.maximum(ncu[vu], 1); tb_n = cnt_tb[vu, vtb]
print(f"features done [{time.time()-t0:.0f}s]", flush=True)

arms = {
    "rep": [in_win, out_win, n_tot, hist_len],
    "fat": [n_imp, noclk_imp, in_last, hrs_sh],
    "tb": [tb_diff, tb_share, tb_n, ncu[vu]],
    "ses": [last_hc, last_gap, ncu[vu]],
}
import lightgbm as lgb
fold = (vu * 2654435761 % 1000003) % 2
quart = (vu * 40503 % 1000033) % 4


def run(cols, seeds=(0, 1)):
    X = np.column_stack([z0] + cols).astype(np.float32)
    zz = np.zeros(n)
    for sd in seeds:
        prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=1000, feature_fraction=1.0,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=4, seed=sd)
        for f in (0, 1):
            tr, te = fold != f, fold == f
            mdl = lgb.train(prm, lgb.Dataset(X[tr], y[tr], init_score=z0[tr]), 250)
            zz[te] += (mdl.predict(X[te], raw_score=True) + z0[te]) / len(seeds)
    return zz


zc = run([])
ac = AUC(y, zc)
print(f"control {ac:.5f} (base {AUC(y, z0):.5f})  [{time.time()-t0:.0f}s]", flush=True)
sel = sys.argv[1:] or list(arms)
allc = []
for a in sel:
    za = run(arms[a]); allc += arms[a]
    d = AUC(y, za) - ac
    dq = [AUC(y[quart == q], za[quart == q]) - AUC(y[quart == q], zc[quart == q]) for q in range(4)]
    print(f"arm {a:4s}: {d:+.5f}  quarters {[round(x, 5) for x in dq]}  [{time.time()-t0:.0f}s]", flush=True)
za = run(allc)
print(f"all arms: {AUC(y, za) - ac:+.5f}", flush=True)
