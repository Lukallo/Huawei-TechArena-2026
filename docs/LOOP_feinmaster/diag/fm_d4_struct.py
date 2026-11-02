#!/usr/bin/env python3
"""fm-discoverer round 4, D4a: data-generating-process structure and the user ACTIVITY channel that F7 did not test,
as residuals OVER A1 (data/fm_exporesid_va.npy), 4 user folds, noise control (fm_d3_common.Gate).
  (1) slate structure: duplicate items inside a slate (train + eval), same-user same-minute events, events per user-day;
  (2) user session structure: inter-event gap distribution; has-click rate of pre-C4 train events by gap since the user's
      previous event (session position) and by whether that previous event had a click (satiation / engagement), at fixed h_len;
  (3) event-level residuals over A1 (uncentred unit-sd event columns): log gap since the user's last pre-C4 impression event,
      gap minus delay (pre-cutoff idle time), previous-event clicked flag, previous-event gap < 1 h (mid-session), on all
      pool events and on u_imp > 0 only;
  (4) new users (u_imp = 0, non-empty history): history click density, age of the last click, history span, as event-level
      columns (z = 0 outside the cohort); and within-event: own-slate taste similarity to the last 1 / 3 history clicks
      minus the all-history mean (recency inside the history), using a pre-C4 click SVD (k = 9, factor 0 dropped).
Label use: pre-C4 train labels for (2) and the prev-click flag (strictly before C4); val labels only through the cross-fit g.
~1.2 GB, ~4 min.
"""
import sys
import os as _os; _FMR = _os.environ.get("FM_ROOT") or _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "../../..")); _FMP = _os.environ.get("FM_POOL_DIR") or _os.path.abspath(_os.path.join(_FMR, "..", "fm_pool"))  # portable paths: FM_ROOT, FM_POOL_DIR
sys.path.insert(0, (_FMR + "/docs/LOOP_feinmaster/diag"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from fm_d3_common import *                       # noqa
from r5b_expo import _unit, NU, NI

F32 = np.float32; C4 = T0 + 4 * DAY; C7 = T0 + 7 * DAY
_z = np.load(f"{ROOT}/data/train.npz")
T = {k: _z[k] for k in ("r_ev", "r_user", "r_item", "r_click", "e_user", "e_ts", "h_off", "h_item", "h_ts")}
y, ri, blend, s0 = load_a1(); n = len(y); E = n // 10
coh, cv = val_cohorts(T, ri); uimp, hl, dh = cv["uimp"], cv["hl"], cv["dh"]
ev_hc = np.bincount(T["r_ev"], weights=T["r_click"], minlength=len(T["e_ts"])) > 0
tgt_ev = T["r_ev"][ri].reshape(-1, 10)[:, 0]
eu_t, ets_t = T["e_user"][tgt_ev].astype(np.int64), T["e_ts"][tgt_ev]
G = Gate(y, s0, E); res = {}; rng = np.random.default_rng(1)
print(f"A1 AUC {AUC(y, s0):.5f} within {within_auc(s0, y):.5f}")
res["noise (within)"] = G.one(cen(rng.normal(size=n)), "control: noise, within-centred")
evz = lambda v: np.repeat((v - v.mean()) / (v.std() + 1e-12), 10)
res["noise (event)"] = G.one(evz(rng.normal(size=E)), "control: noise, event-level")

print("\n(1) slate structure")
_ez = np.load(f"{ROOT}/data/eval.npz", allow_pickle=True)
for name, R in (("train", T), ("eval", {"r_item": _ez["r_item"]})):
    it = R["r_item"].reshape(-1, 10)
    nd = (np.sort(it, 1)[:, 1:] == np.sort(it, 1)[:, :-1]).any(1)
    print(f"  {name}: events with a duplicate item in the slate {nd.sum():,} / {len(it):,}")
    if name == "train" and nd.sum() > 0:
        yy = R["r_click"].reshape(-1, 10)[nd]
        print(f"    has-click rate in those events {(yy.sum(1) > 0).mean():.3f} vs all {ev_hc.mean():.3f}")
ue = np.unique(T["e_user"].astype(np.int64) * (1 << 40) + T["e_ts"], return_counts=True)[1]
print(f"  same-user same-minute events: {(ue > 1).sum():,} user-minutes with > 1 event (max {ue.max()})")
ud = np.unique(T["e_user"].astype(np.int64) * 64 + (T["e_ts"] - T0) // DAY, return_counts=True)[1]
print(f"  events per user-day: mean {ud.mean():.2f}, quantiles 50/90/99 {np.percentile(ud, [50, 90, 99])}, max {ud.max()}")

print("\n(2) session structure on pre-C4 train events")
o = np.lexsort((T["e_ts"], T["e_user"])); u_s, t_s = T["e_user"][o], T["e_ts"][o]
same = np.r_[False, u_s[1:] == u_s[:-1]]
gap = np.full(len(o), np.nan); gap[same] = (t_s[1:] - t_s[:-1])[same[1:]] / 3600.0
prev_hc = np.zeros(len(o), bool); prev_hc[same] = ev_hc[o][:-1][same[1:]]
gap_e = np.empty(len(o)); gap_e[o] = gap; prevhc_e = np.empty(len(o), bool); prevhc_e[o] = prev_hc
hl_e = T["h_off"][1:] - T["h_off"][:-1]
pre = T["e_ts"] < C4
g = gap_e[pre & ~np.isnan(gap_e)]
print(f"  inter-event gap (h) quantiles 10/25/50/75/90/99: {np.round(np.percentile(g, [10, 25, 50, 75, 90, 99]), 2)}; share < 1 h {(g < 1).mean():.3f}, < 10 min {(g < 1 / 6).mean():.3f}")
GB = [(0, 1 / 6), (1 / 6, 1), (1, 6), (6, 24), (24, 48), (48, 96), (96, 1e9)]
HB = [(0, 0), (1, 4), (5, 9), (10, 19), (20, 20)]
print("  has-click rate by h_len bin x gap-since-previous-event bin (first events of a user: 'none'):")
for a, b in HB:
    mh = pre & (hl_e >= a) & (hl_e <= b)
    cells = [f"none:{ev_hc[mh & np.isnan(gap_e)].mean():.3f}({(mh & np.isnan(gap_e)).sum()})"]
    for lo, hi in GB:
        mm = mh & (gap_e >= lo) & (gap_e < hi)
        cells.append(f"{lo:g}-{hi:g}h:{ev_hc[mm].mean():.3f}({mm.sum()})" if mm.sum() else "-")
    print(f"    h{a}-{b}: " + " ".join(cells))
print("  has-click rate by h_len bin x previous-event-clicked (pre-C4, events with a previous event):")
for a, b in HB:
    mh = pre & (hl_e >= a) & (hl_e <= b) & ~np.isnan(gap_e)
    print(f"    h{a}-{b}: prev no-click {ev_hc[mh & ~prevhc_e].mean():.3f}({(mh & ~prevhc_e).sum()})  prev click {ev_hc[mh & prevhc_e].mean():.3f}({(mh & prevhc_e).sum()})"
          f"  | gap < 1 h: {ev_hc[mh & ~prevhc_e & (gap_e < 1)].mean():.3f} / {ev_hc[mh & prevhc_e & (gap_e < 1)].mean():.3f}")

print("\n(3) event-level activity columns over A1 (pool events; last pre-C4 impression event of the user)")
# last pre-C4 event per user and its has-click
last_ts = np.full(NU, -1, np.int64); last_hc = np.zeros(NU, bool)
pre_idx = np.where(pre)[0]; op = pre_idx[np.lexsort((T["e_ts"][pre_idx], T["e_user"][pre_idx]))]
np.maximum.at(last_ts, T["e_user"][op], T["e_ts"][op])
last_hc[T["e_user"][op]] = ev_hc[op]            # sorted by ts within user: the last assignment wins
has_prev = last_ts[eu_t] >= 0
gap_t = np.where(has_prev, (ets_t - last_ts[eu_t]) / 3600.0, np.nan)
idle_t = np.where(has_prev, (C4 - last_ts[eu_t]) / 3600.0, np.nan)
print(f"  pool events with a pre-C4 event {has_prev.sum():,} / {E:,}; gap quantiles 10/50/90 {np.round(np.nanpercentile(gap_t, [10, 50, 90]), 1)} h; "
      f"pre-C4 idle quantiles {np.round(np.nanpercentile(idle_t, [10, 50, 90]), 1)} h")
hc_t = y.reshape(-1, 10).sum(1) > 0
print("  val has-click rate by pre-C4 idle bin (u_imp > 0): " + " ".join(
    f"{lo:g}-{hi:g}h:{hc_t[has_prev & (idle_t >= lo) & (idle_t < hi)].mean():.3f}({(has_prev & (idle_t >= lo) & (idle_t < hi)).sum()})" for lo, hi in GB[2:]))
print("  val has-click rate by previous-event-clicked (u_imp > 0): "
      f"no {hc_t[has_prev & ~last_hc[eu_t]].mean():.3f}({(has_prev & ~last_hc[eu_t]).sum()}) yes {hc_t[has_prev & last_hc[eu_t]].mean():.3f}({(has_prev & last_hc[eu_t]).sum()})")
fill = lambda v: np.where(np.isnan(v), np.nanmean(v), v)
cols = {
    "log gap since last pre-C4 event": np.log1p(fill(gap_t)),
    "log pre-C4 idle (gap - delay)": np.log1p(fill(idle_t)),
    "prev event clicked flag": last_hc[eu_t].astype(float),
    "prev event clicked x log gap": last_hc[eu_t] * np.log1p(fill(gap_t)),
    "idle < 1 h (mid-session at cutoff)": (fill(idle_t) < 1).astype(float),
    "log delay": np.log1p(dh.reshape(-1, 10)[:, 0]),
}
for k, v in cols.items():
    res[k] = G.one(evz(v), k)
    res[k + " [u_imp>0]"] = G.one(evz(np.where(has_prev, v, 0.0)) * np.repeat(has_prev, 10), k + " [u_imp > 0 only]")

print("\n(4) new users (u_imp = 0, h_len > 0): history-timestamp columns (event-level) and history recency (within)")
ho = T["h_off"]; nu_ev = (uimp.reshape(-1, 10)[:, 0] == 0) & (hl.reshape(-1, 10)[:, 0] > 0)
print(f"  new-user events with history {nu_ev.sum():,}")
hcnt = (ho[tgt_ev + 1] - ho[tgt_ev]).astype(float)
h_last = np.array([T["h_ts"][ho[e + 1] - 1] if ho[e + 1] > ho[e] else T0 for e in tgt_ev], np.int64)
h_first = np.array([T["h_ts"][ho[e]] if ho[e + 1] > ho[e] else T0 for e in tgt_ev], np.int64)
span_d = np.maximum((h_last - h_first) / DAY, 1 / 24)
ncols = {
    "nu: log history click density (clicks/day of span)": np.log(hcnt / span_d + 1e-3),
    "nu: log age of last history click (h)": np.log1p((ets_t - h_last) / 3600.0),
    "nu: log history span (d)": np.log(span_d),
    "nu: h_len": hcnt,
}
for k, v in ncols.items():
    z = np.where(nu_ev, v, 0.0); z = np.where(nu_ev, (z - z[nu_ev].mean()) / (z[nu_ev].std() + 1e-9), 0.0)
    res[k] = G.one(np.repeat(z, 10), k)
# taste SVD on pre-C4 clicks + warm-up history (as fm_d3_ctx (6)): similarity of the slate item to the last-k history clicks
m = T["e_ts"][T["r_ev"]] < C4
cu, ci = T["r_user"][m][T["r_click"][m] == 1].astype(np.int64), T["r_item"][m][T["r_click"][m] == 1].astype(np.int64)
hidx = np.concatenate([np.arange(ho[e], ho[e + 1]) for e in tgt_ev])
hu = np.repeat(eu_t, ho[tgt_ev + 1] - ho[tgt_ev]); hts = T["h_ts"][hidx]; hit = T["h_item"][hidx].astype(np.int64)
assert (hts < C4).all(); keep = hts < T0
key = np.unique(np.r_[cu, hu[keep]] * NI + np.r_[ci, hit[keep]]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=9, random_state=0); o9 = np.argsort(-s)
V = _unit(Vt[o9].T[:, 1:] * np.sqrt(s[o9][1:])).astype(F32); del M, Mn
say("taste svd")
tgt_i = T["r_item"][ri].astype(np.int64); vi = V[tgt_i]
# per event: mean of history item vectors (all), of the last 1 and last 3 (history is ordered oldest -> newest)
hn = ho[tgt_ev + 1] - ho[tgt_ev]; hm_all = np.zeros((E, 8), F32); hm_1 = np.zeros((E, 8), F32); hm_3 = np.zeros((E, 8), F32)
eid = np.repeat(np.arange(E), hn); pos_from_end = np.concatenate([np.arange(k, 0, -1) for k in hn])
np.add.at(hm_all, eid, V[hit]); hm_all /= np.maximum(hn, 1)[:, None]
np.add.at(hm_1, eid[pos_from_end <= 1], V[hit[pos_from_end <= 1]])
np.add.at(hm_3, eid[pos_from_end <= 3], V[hit[pos_from_end <= 3]]); hm_3 /= np.maximum(np.minimum(hn, 3), 1)[:, None]
cos = lambda a, b: (a * b).sum(1) / (np.linalg.norm(a, axis=1) + 1e-9) / (np.linalg.norm(b, axis=1) + 1e-9)
c_all = cos(vi, np.repeat(hm_all, 10, 0)); c_1 = cos(vi, np.repeat(hm_1, 10, 0)); c_3 = cos(vi, np.repeat(hm_3, 10, 0))
hmask = np.repeat(hl.reshape(-1, 10)[:, 0] > 0, 10); numask = np.repeat(nu_ev, 10)
for k, v in (("taste cos last-1 minus all-history", c_1 - c_all), ("taste cos last-3 minus all-history", c_3 - c_all),
             ("control: taste cos all-history", c_all)):
    res[k] = G.one(cen(np.where(hmask, v, 0.0)), k)
    res[k + " [new users]"] = G.one(cen(np.where(numask, v, 0.0)), k + " [new users]")
# time-weighted history (recency weight on history clicks, tau 7 d)
w = np.exp(-(ets_t[eid] - hts) / (7 * DAY)).astype(F32); hm_w = np.zeros((E, 8), F32); np.add.at(hm_w, eid, V[hit] * w[:, None])
c_w = cos(vi, np.repeat(hm_w, 10, 0))
res["taste cos recency-weighted (7 d) minus all"] = G.one(cen(np.where(hmask, c_w - c_all, 0.0)), "taste cos recency-weighted (tau 7 d) minus all")

print("\nsummary (held-out delta over A1, 4 user folds):")
for k, v in sorted(res.items(), key=lambda kv: -kv[1][0].mean()):
    print(f"  {v[0].mean():+.6f} ({(v[0] > 0).sum()}/4) {k}")
say("done")
