#!/usr/bin/env python3
"""box2 GRID E features (4 Nov): label-free EVENT-level aggregates for the event-mean offset grid. One function for both sides:
  val : cut C4 = 1737676800, events = the pool val events (train r_ev[va_rowidx], 10 contiguous rows each), past = train events < C4
  eval: cut C7 = 1737936000, events = data/eval.npz events, past = all train events (all < C7)
Only data strictly before the cut (past events' labels / slates / histories) plus the event's own slate and own history (all entries
before the event) are read. Output per side: box/work/gridE/feats_<side>.npz with F (n_events x n_feat float64) and names; the
row-level column for event e is F[e] repeated on its rows (val: pool va_rowidx order; eval: eval.npz row order via r_ev).
usage: python box/box2_gridE_feats.py val|eval
"""
import os, sys, time
import numpy as np

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
SIDE = sys.argv[1]; OUT = "box/work/gridE"; os.makedirs(OUT, exist_ok=True)
T0, DAY, H = 1737331200, 86400, 3600.0
CUT = {"val": 1737676800, "eval": 1737936000, "d6": 1737849600}[SIDE]   # d6: R152 fresh split (box5's day-6 rows, cut C6)
T = np.load("data/train.npz"); r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_ts, e_user, h_off, h_item, h_ts = T["e_ts"].astype(np.int64), T["e_user"].astype(np.int64), T["h_off"], T["h_item"].astype(np.int64), T["h_ts"].astype(np.int64)
NI = int(r_item.max()) + 1
if SIDE in ("val", "d6"):
    vri = (np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"] if SIDE == "val"
           else np.load("/home/dcvetkovic/work/perftest/combo_in/box5_d6_rows.npy")).astype(np.int64)
    EV = r_ev[vri][::10]; assert (r_ev[vri].reshape(-1, 10) == EV[:, None]).all()
    eu, ets = e_user[EV], e_ts[EV]; slate = r_item[vri].reshape(-1, 10)
    hoff = np.stack([h_off[EV], h_off[EV + 1]], 1); HI, HT = h_item, h_ts
    etb, edt = T["e_tb"][EV].astype(np.float64), T["e_dt"][EV].astype(np.float64)
else:
    Ev = np.load("data/eval.npz"); er = Ev["r_ev"].astype(np.int64)
    order = np.argsort(er, kind="stable"); assert (np.bincount(er) == 10).all()
    nE = len(Ev["e_user"]); eu, ets = Ev["e_user"].astype(np.int64), Ev["e_ts"].astype(np.int64)
    slate = Ev["r_item"].astype(np.int64)[order].reshape(nE, 10)
    hoff = np.stack([Ev["h_off"][:-1], Ev["h_off"][1:]], 1); HI, HT = Ev["h_item"].astype(np.int64), Ev["h_ts"].astype(np.int64)
    etb, edt = Ev["e_tb"].astype(np.float64), Ev["e_dt"].astype(np.float64)
nE = len(eu); assert (ets >= CUT).all()
say(f"{SIDE}: {nE:,} events, cut {CUT}")
NU = int(max(r_user.max(), e_user.max(), eu.max())) + 1
F, names = [], []
add = lambda n, v: (F.append(np.asarray(v, np.float64)), names.append(n))
lg = np.log1p

# ---------- past events / rows (< cut)
pe = np.flatnonzero(e_ts < CUT); pr = np.flatnonzero(e_ts[r_ev] < CUT)
has = np.zeros(len(e_ts), bool); has[r_ev[r_click == 1]] = True
pu, pts, phas = e_user[pe], e_ts[pe], has[pe]
n_ev = np.bincount(pu, minlength=NU).astype(float); n_hc = np.bincount(pu, weights=phas, minlength=NU)
n_clk = np.bincount(r_user[pr], weights=r_click[pr], minlength=NU); n_imp = np.bincount(r_user[pr], minlength=NU).astype(float)
add("u_log_ev", lg(n_ev[eu])); add("u_log_hcev", lg(n_hc[eu])); add("u_log_clk", lg(n_clk[eu])); add("u_log_imp", lg(n_imp[eu]))
p0 = phas.mean()
for a in (1, 5, 20):
    add(f"u_hc_rate_a{a}", (n_hc[eu] + a * p0) / (n_ev[eu] + a))
add("u_clk_per_ev", (n_clk[eu] + 1) / (n_ev[eu] + 1))
for w in (24, 72, 168):
    m = pts >= CUT - w * 3600
    nw = np.bincount(pu[m], minlength=NU).astype(float); hw = np.bincount(pu[m], weights=phas[m], minlength=NU)
    add(f"u_log_ev_{w}h", lg(nw[eu])); add(f"u_hc_rate_{w}h", (hw[eu] + 5 * p0) / (nw[eu] + 5))
last = np.full(NU, -1, np.int64); np.maximum.at(last, pu, pts); first = np.full(NU, np.iinfo(np.int64).max); np.minimum.at(first, pu, pts)
hasp = n_ev[eu] > 0
add("u_h_since_last_ev_cut", np.where(hasp, (CUT - last[eu]) / H, 1e3)); add("u_h_since_first_ev_cut", np.where(hasp, (CUT - first[eu]) / H, 0))
add("u_mean_gap_h", np.where(n_ev[eu] > 1, (last[eu] - first[eu]) / H / np.maximum(n_ev[eu] - 1, 1), 1e3))
add("u_delay_since_last_ev_h", np.where(hasp, (ets - last[eu]) / H, 1e3))
lastc = np.full(NU, -1, np.int64); np.maximum.at(lastc, pu[phas], pts[phas])
add("u_h_since_last_hc_ev", np.where(lastc[eu] >= 0, (ets - lastc[eu]) / H, 1e3))
add("e_h_since_cut", (ets - CUT) / H)
# distinct clicked items / repeat share in past label clicks
pc = pr[r_click[pr] == 1]; k = np.unique(r_user[pc] * NI + r_item[pc]); nd = np.bincount(k // NI, minlength=NU).astype(float)
add("u_distinct_clk_share", np.where(n_clk[eu] > 0, nd[eu] / np.maximum(n_clk[eu], 1), 1.0))
say("user past aggregates done")

# ---------- own history (entries before the event)
hl = (hoff[:, 1] - hoff[:, 0]).astype(float)
hev = np.repeat(np.arange(nE), hoff[:, 1] - hoff[:, 0]); hidx = np.concatenate([np.arange(a, b) for a, b in hoff]) if hl.sum() else np.zeros(0, int)
hts, hit = HT[hidx], HI[hidx]
add("h_len", hl)
hmax = np.full(nE, -1, np.int64); np.maximum.at(hmax, hev, hts); hmin = np.full(nE, np.iinfo(np.int64).max); np.minimum.at(hmin, hev, hts)
add("h_recency_h", np.where(hl > 0, (ets - hmax) / H, 1e3)); add("h_span_h", np.where(hl > 0, (hmax - hmin) / H, 0))
for w in (24, 168):
    add(f"h_n_{w}h", np.bincount(hev, weights=(ets[hev] - hts) <= w * 3600, minlength=nE))
add("h_warmup_share", np.where(hl > 0, np.bincount(hev, weights=hts < T0, minlength=nE) / np.maximum(hl, 1), 0))
add("h_precut_share", np.where(hl > 0, np.bincount(hev, weights=hts < CUT, minlength=nE) / np.maximum(hl, 1), 0))
kd = np.unique(hev * NI + hit); add("h_distinct_share", np.where(hl > 0, np.bincount(kd // NI, minlength=nE) / np.maximum(hl, 1), 1))
say("own history done")

# ---------- item stats (< cut) and slate aggregates
i_imp = np.bincount(r_item[pr], minlength=NI).astype(float); i_clk = np.bincount(r_item[pr], weights=r_click[pr], minlength=NI)
gctr = i_clk.sum() / i_imp.sum()
i_first = np.full(NI, np.iinfo(np.int64).max); np.minimum.at(i_first, r_item[pr], e_ts[r_ev[pr]])
i_lastc = np.full(NI, -1, np.int64); np.maximum.at(i_lastc, r_item[pc], e_ts[r_ev[pc]])
# history entries of PAST events only (mia's 03:23 audit: histories of post-cut events re-count pre-cut clicks once per later
# window, a val-only path, since eval has no events after C7); entries h_ts < CUT of events with e_ts < CUT
hev_all = np.repeat(np.arange(len(e_ts)), np.diff(h_off)); hp = np.flatnonzero((h_ts < CUT) & (e_ts[hev_all] < CUT))
i_hist = np.bincount(h_item[hp], minlength=NI).astype(float)
stats = {"pop": lg(i_imp), "clk": lg(i_clk), "ctr": (i_clk + 20 * gctr) / (i_imp + 20), "histpop": lg(i_hist),
         "age_h": np.where(i_first < np.iinfo(np.int64).max, (CUT - i_first) / H, 0.0),
         "lastclk_h": np.where(i_lastc >= 0, (CUT - i_lastc) / H, 1e3)}
for s, v in stats.items():
    M = v[slate]
    add(f"s_{s}_mean", M.mean(1)); add(f"s_{s}_sd", M.std(1)); add(f"s_{s}_min", M.min(1)); add(f"s_{s}_med", np.median(M, 1))
    if s not in ("pop",):
        add(f"s_{s}_max", M.max(1))
add("s_new_items", (i_imp[slate] == 0).sum(1)); add("s_cold_items", (i_imp[slate] < 20).sum(1))
add("s_distinct_items", np.array([len(set(r)) for r in slate.tolist()]))
say("slate item aggregates done")

# ---------- repeats / seen-before
inh = np.zeros_like(slate, bool)
for e in range(nE):
    a, b = hoff[e]
    if b > a:
        inh[e] = np.isin(slate[e], HI[a:b])
add("s_n_in_history", inh.sum(1))
ku = np.unique(r_user[pr] * NI + r_item[pr]); kc = np.unique(r_user[pc] * NI + r_item[pc])
sk = (eu[:, None] * NI + slate).ravel()
add("s_n_shown_before", np.isin(sk, ku).reshape(nE, 10).sum(1)); add("s_n_clicked_before", np.isin(sk, kc).reshape(nE, 10).sum(1))
say("repeat counts done")

# ---------- taste alignment (Rocchio user = mean of own-history item vectors, else past-click items; cos with slate items)
src = {"lw": f"box/work/k24/sphfit_c{CUT}_k24_lw.npy", "r25": f"box/work/i2c_r25gb1/sphfit_c{CUT}_k24_r25gb1.npy",
       "b14": {"val": "box/work/r101/joint_b14.npz", "eval": "box/work/r101/joint_ev_b14.npz", "d6": "box/work/r101c6/joint_b14.npz"}[SIDE]}
for nm, p in src.items():
    V = (np.load(p)["V"] if p.endswith(".npz") else np.load(p)).astype(np.float64)
    V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-12)
    U = np.zeros((nE, V.shape[1])); np.add.at(U, hev, V[hit])
    noh = hl == 0
    if noh.any():                       # fall back to past label clicks of the user
        pcu = np.zeros((NU, V.shape[1])); np.add.at(pcu, r_user[pc], V[r_item[pc]]); U[noh] = pcu[eu[noh]]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)
    S = np.einsum("ek,ejk->ej", U, V[slate])
    add(f"t_{nm}_mean", S.mean(1)); add(f"t_{nm}_sd", S.std(1)); add(f"t_{nm}_max", S.max(1)); add(f"t_{nm}_min", S.min(1))
    add(f"t_{nm}_top3", np.sort(S, 1)[:, -3:].mean(1)); add(f"t_{nm}_upos", (S > 0).sum(1))
    # round 2 (Marsellus 02:23): quantiles, #items with cos > 0.5, popularity-weighted taste mean
    add(f"t_{nm}_q25", np.quantile(S, 0.25, axis=1)); add(f"t_{nm}_q75", np.quantile(S, 0.75, axis=1))
    add(f"t_{nm}_n05", (S > 0.5).sum(1))
    wp = lg(i_imp)[slate]; add(f"t_{nm}_popw", (S * wp).sum(1) / np.maximum(wp.sum(1), 1e-9))
    say(f"taste {nm} done")

# ---------- time
hod = (ets % DAY) / H; add("time_hour_sin", np.sin(2 * np.pi * hod / 24)); add("time_hour_cos", np.cos(2 * np.pi * hod / 24))
add("time_dow", ((ets - T0) // DAY) % 7); add("e_tb", etb); add("e_dt", edt)

F = np.column_stack(F); assert np.isfinite(F).all(), [n for n, c in zip(names, F.T) if not np.isfinite(c).all()]
np.savez(f"{OUT}/feats_{SIDE}.npz", F=F, names=np.array(names))
say(f"FEATS_OK {SIDE}: {F.shape[1]} features x {nE:,} events")
