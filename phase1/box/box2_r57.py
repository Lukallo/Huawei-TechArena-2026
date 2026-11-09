#!/usr/bin/env python3
"""box2 R57: combo13 residual anatomy (laptop 3 Nov 13:22).

Per val row (pool r6_rg va_rowidx = each user's first event at/after C4, 10 rows per event), combo13's val score vs y.
Pair accounting: every (positive, negative) pair is WITHIN (same event) or BETWEEN (different events). For each slice:
  - within AUC: same-event pairs. Event-level slices use all pairs of their events; row-level slices (item / candidate
    properties) report pos-side (positive row in the slice, vs every negative of its event) and neg-side (negative row in the
    slice, vs every positive of its event);
  - global AUC on the slice's rows (event-level slices) and the share of its misordered pairs that are between-event;
  - excess misordered within-pairs = pairs x (overall within AUC - slice within AUC) = the AUC-deficit x weight ranking key,
    expressed as a share of all misordered within-pairs (positive = the slice is worse than average).
Usage: .venv/bin/python box/box2_r57.py [combo13_va.npy] [kept.json]  -> box/work/box2_r57/{r57_table.tsv, r57_rows.npz}
"""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
VA = sys.argv[1] if len(sys.argv) > 1 else "../fm2/box2_combo13_va.npy"
KEPT = sys.argv[2] if len(sys.argv) > 2 else "box/work/box2_kept_combo13.json"
OUT = "box/work/box2_r57"; os.makedirs(OUT, exist_ok=True)
T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY          # T0 = Mon 2025-01-20 00:00 UTC

T = np.load("data/train.npz"); P = np.load("adx/pool_rg/pool_r6_rg.npz")
vri = P["va_rowidx"].astype(np.int64); y = P["y_va"].astype(np.int8)
s = np.load(VA).astype(np.float64); assert len(s) == len(vri) == len(y)
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts, e_user, h_off, h_item, h_ts = T["e_ts"], T["e_user"].astype(np.int64), T["h_off"], T["h_item"].astype(np.int64), T["h_ts"]
r_ts = e_ts[r_ev]; NI = int(r_item.max()) + 1
ev = r_ev[vri]; u = r_user[vri]; it = r_item[vri]
E = len(vri) // 10
assert (ev.reshape(E, 10) == ev.reshape(E, 10)[:, :1]).all() and (e_ts[ev] >= C4).all()
Y = y.reshape(E, 10).astype(np.float64); S = s.reshape(E, 10)
npos_e, nneg_e = Y.sum(1), 10 - Y.sum(1)
say(f"val rows {len(vri):,}, events {E:,}, events with a click {np.mean(npos_e > 0):.4f}, mean clicks/event {npos_e.mean():.3f}")

# ---- per-row within-event pair counts (ties 0.5)
gt = (S[:, :, None] > S[:, None, :]) + 0.5 * (S[:, :, None] == S[:, None, :])         # [e, i, j] = s_i beats s_j
c_pos = (gt * (1 - Y)[:, None, :]).sum(2) * Y                                          # positive i: negatives it beats
c_neg = (gt.transpose(0, 2, 1) * Y[:, None, :]).sum(2) * (1 - Y)                       # negative i: positives that beat it
n_pos_pairs = (Y * nneg_e[:, None]).ravel(); n_neg_pairs = ((1 - Y) * npos_e[:, None]).ravel()
c_pos, c_neg = c_pos.ravel(), c_neg.ravel()
W_ALL = n_pos_pairs.sum(); AUC_W = c_pos.sum() / W_ALL
AUC_G = roc_auc_score(y, s)
NP, NN = int(y.sum()), int(len(y) - y.sum()); G_ALL = NP * NN
g_correct = AUC_G * G_ALL; b_correct = g_correct - c_pos.sum(); B_ALL = G_ALL - W_ALL
say(f"combo13 val: global AUC {AUC_G:.5f}, within-event AUC {AUC_W:.5f} ({W_ALL:,.0f} pairs), between-event AUC "
    f"{b_correct / B_ALL:.5f}; misordered pairs within {(W_ALL - c_pos.sum()):,.0f} = "
    f"{(W_ALL - c_pos.sum()) / (G_ALL - g_correct):.4f} of all misordered")
MIS_W = W_ALL - c_pos.sum()
# global (leaderboard) pair counts per row: positive i vs ALL negatives; negative j vs ALL positives (ties 0.5)
sn = np.sort(s[y == 0]); sp_ = np.sort(s[y == 1])
g_pos = np.where(y == 1, np.searchsorted(sn, s, "left") + 0.5 * (np.searchsorted(sn, s, "right") - np.searchsorted(sn, s, "left")), 0.0)
g_neg = np.where(y == 0, (NP - np.searchsorted(sp_, s, "right")) + 0.5 * (np.searchsorted(sp_, s, "right") - np.searchsorted(sp_, s, "left")), 0.0)
assert abs(g_pos.sum() / G_ALL - AUC_G) < 1e-9
MIS_G = G_ALL - g_pos.sum()
smax = S.max(1); hasc = (npos_e > 0).astype(int)
say(f"event-level AUC (max score per event vs event has a click): {roc_auc_score(hasc, smax):.5f}; events with a click {hasc.mean():.4f}")

# ---- slice features
pre = r_ts < C4
ev_pre = np.unique(r_ev[pre])                                                   # pre-cut events (with labels)
ev_has = np.zeros(len(e_ts), bool); ev_has[r_ev[r_click == 1]] = True
pu_n = pd.Series(1, index=e_user[ev_pre]).groupby(level=0).sum()
pu_c = pd.Series(ev_has[ev_pre].astype(int), index=e_user[ev_pre]).groupby(level=0).sum()
n_ev = pu_n.reindex(u).fillna(0).values; n_clk_ev = pu_c.reindex(u).fillna(0).values
F = {}
F["user_pre_events"] = pd.cut(n_ev, [-1, 0, 2, 5, 10, 20, np.inf], labels=["0", "1-2", "3-5", "6-10", "11-20", "21+"]).astype(str)
rate = np.where(n_ev > 0, n_clk_ev / np.maximum(n_ev, 1), np.nan)
F["user_click_rate"] = np.where(n_ev == 0, "no_pre_events",
                                pd.cut(rate, [-0.01, 0, 0.25, 0.5, 0.75, 0.999, 1.0], labels=["0", "(0,.25]", "(.25,.5]", "(.5,.75]", "(.75,1)", "1"]).astype(str))
hrs = (e_ts[ev] - C4) / 3600
F["hours_since_cut"] = pd.cut(hrs, [-0.01, 6, 12, 24, 48, 72, np.inf], labels=["0-6", "6-12", "12-24", "24-48", "48-72", "72+"]).astype(str)
F["dow"] = np.array(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])[((e_ts[ev] - T0) // DAY) % 7]
F["hour_utc"] = pd.cut((e_ts[ev] % DAY) / 3600, [-0.01, 6, 9, 12, 15, 18, 21, 24], labels=["0-6", "6-9", "9-12", "12-15", "15-18", "18-21", "21-24"]).astype(str)
iclk = np.bincount(r_item[pre & (r_click == 1)], minlength=NI)[it]
nz = iclk > 0
dec = np.full(len(it), "0 clicks", dtype=object)
dec[nz] = pd.qcut(rankdata(iclk[nz], method="average"), 10, labels=[f"D{k}" for k in range(1, 11)]).astype(str)
F["item_clicks_decile"] = dec.astype(str)
hev = np.repeat(np.arange(len(e_ts)), np.diff(h_off))
first = np.full(NI, np.inf)
np.minimum.at(first, r_item[pre], r_ts[pre]); hp = h_ts < C4; np.minimum.at(first, h_item[hp], h_ts[hp].astype(np.float64))
age_d = (C4 - first[it]) / DAY
F["item_age_days"] = np.where(np.isinf(age_d), "new (unseen pre-cut)",
                              pd.cut(np.where(np.isinf(age_d), 0, age_d), [-0.01, 1, 2, 3, 4, 7, np.inf], labels=["<1", "1-2", "2-3", "3-4", "4-7", "7+"]).astype(str))
own = {}
oe = ev[::10]
inh = np.zeros(len(vri), bool)
for k, e in enumerate(oe):
    hs = set(h_item[h_off[e]:h_off[e + 1]].tolist())
    if hs:
        inh[k * 10:(k + 1) * 10] = np.isin(it[k * 10:(k + 1) * 10], list(hs))
F["cand_in_history"] = np.where(inh, "in_history", "not_in_history")
nrep = inh.reshape(E, 10).sum(1)
F["slate_repeats"] = np.repeat(pd.cut(nrep, [-1, 0, 1, 2, 3, 5, 10], labels=["0", "1", "2", "3", "4-5", "6-10"]).astype(str), 10)
hlen = np.diff(h_off)[oe]
F["history_len"] = np.repeat(pd.cut(hlen, [-1, 0, 5, 10, 15, 19, 1000], labels=["0", "1-5", "6-10", "11-15", "16-19", "20"]).astype(str), 10)

# member disagreement: sd of the 18 kept members' (gate.py rank-normalised) val columns, per row
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
G.kept = json.load(open(KEPT)); Sv = G.pool("va")
assert (G.vri == vri).all()
kn = [f["name"] for f in G.kept]
M = np.column_stack([Sv[n][0] for n in kn]).astype(np.float64)
M = np.column_stack([rankdata(M[:, j]) / len(M) for j in range(M.shape[1])])
sd = M.std(1)
F["member_rank_sd_decile"] = pd.qcut(sd, 10, labels=[f"D{k}" for k in range(1, 11)]).astype(str)
esd = sd.reshape(E, 10).mean(1)
F["event_member_sd_quintile"] = np.repeat(pd.qcut(esd, 5, labels=[f"Q{k}" for k in range(1, 6)]).astype(str), 10)
EVENT_LEVEL = {"user_pre_events", "user_click_rate", "hours_since_cut", "dow", "hour_utc", "slate_repeats", "history_len",
               "event_member_sd_quintile"}
say(f"features built; kept members {len(kn)}")

# ---- table
rows = []
for f, lab in F.items():
    lab = np.asarray(lab)
    for v in sorted(np.unique(lab)):
        m = lab == v
        if f in EVENT_LEVEL:
            wp = n_pos_pairs[m].sum(); wc = c_pos[m].sum()
            aw = wc / wp if wp else np.nan
            ag = roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan
            npp, nnn = int(y[m].sum()), int(m.sum() - y[m].sum()); gp = npp * nnn
            mis_g = gp * (1 - ag); mis_w = wp - wc
            rows.append(dict(slice=f, value=v, level="event", rows=int(m.sum()), row_share=m.mean(), ctr=y[m].mean(),
                             within_auc=aw, within_pairs=wp, global_auc=ag, between_share_of_misordered=(mis_g - mis_w) / mis_g if gp else np.nan,
                             excess_mis_within=wp * (AUC_W - aw), excess_share=wp * (AUC_W - aw) / MIS_W))
        else:
            pp, pc = n_pos_pairs[m].sum(), c_pos[m].sum(); qp, qc = n_neg_pairs[m].sum(), c_neg[m].sum()
            aw_p = pc / pp if pp else np.nan; aw_n = qc / qp if qp else np.nan
            ex = (pp * (AUC_W - aw_p) if pp else 0) + (qp * (AUC_W - aw_n) if qp else 0)
            rows.append(dict(slice=f, value=v, level="row", rows=int(m.sum()), row_share=m.mean(), ctr=y[m].mean(),
                             within_auc=np.nan, within_pairs=pp + qp, pos_side_within_auc=aw_p, neg_side_within_auc=aw_n,
                             global_auc=roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan,
                             excess_mis_within=ex / 2, excess_share=ex / 2 / MIS_W))
for r in rows:
    m = np.asarray(F[r["slice"]]) == r["value"]
    gp_p = (y[m] == 1).sum() * NN; gp_n = (y[m] == 0).sum() * NP
    ap = g_pos[m].sum() / gp_p if gp_p else np.nan; an = g_neg[m].sum() / gp_n if gp_n else np.nan
    exg = (gp_p * (AUC_G - ap) if gp_p else 0) + (gp_n * (AUC_G - an) if gp_n else 0)
    r.update(g_pos_side_auc=ap, g_neg_side_auc=an, excess_global_share=exg / 2 / MIS_G)
    if r["level"] == "event":
        me = m.reshape(E, 10)[:, 0]
        r["event_auc"] = roc_auc_score(hasc[me], smax[me]) if 0 < hasc[me].sum() < me.sum() else np.nan
        r["event_click_rate"] = hasc[me].mean()
tab = pd.DataFrame(rows)
tab.to_csv(f"{OUT}/r57_table.tsv", sep="\t", index=False, float_format="%.5f")
np.savez_compressed(f"{OUT}/r57_rows.npz", **{k: np.asarray(v) for k, v in F.items()}, member_sd=sd, y=y, s=s, vri=vri)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
cols = ["slice", "value", "row_share", "ctr", "within_auc", "pos_side_within_auc", "neg_side_within_auc", "global_auc",
        "g_pos_side_auc", "g_neg_side_auc", "event_auc", "excess_share", "excess_global_share"]
for f in F:
    print(tab[tab.slice == f][cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\n=== RANKED by excess misordered GLOBAL pairs (leaderboard AUC deficit x weight; share of all misordered pairs)")
print(tab.sort_values("excess_global_share", ascending=False)[cols].head(25).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print("\n=== RANKED by excess misordered WITHIN-event pairs (slate-ranking deficit x weight)")
print(tab.sort_values("excess_share", ascending=False)[cols].head(15).to_string(index=False, float_format=lambda x: f"{x:.4f}"))
say("R57_OK")
