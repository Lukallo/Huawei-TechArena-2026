#!/usr/bin/env python3
"""box4 R58: cold-user population columns (osprey spec, research_notes/2026-11-03_osprey_r59_gapsweep.md, "R58 column spec").
Rows = box1's K24 lineage (box/work/k24 {v_Rtr, v_Rva} | {final_Rtr, final_Rev}; md5 == box5's). Training block d at c = T0 + d days,
test rows at C4 (val) / C7 (final). Output box/work/r58/cold_{val,final}.npz: Ftr / Ate float32 (n, 6), names, Rtr, Rte, mode.
Evidence at cutoff c (asserted):
  labels      = train rows with e_ts < c (past events);  COLD past event = its own history length diff(h_off) <= 4
  click log   = deduped (user, item): histories (train + eval) with h_ts < c, plus train clicks with e_ts < c
  impressions = train rows with e_ts < c (exposure SVD as box/family.py core: binary user x item, degree^-0.5 normalised, K 24)
Columns:
  1 g_ictr_cold     (clicks_i,cold + 20 p0_cold) / (imps_i,cold + 20)
  2 g_ictr_cold_lr  log(g_ictr_cold / i_ctr_sm), i_ctr_sm = (clicks_i + 20 p0_all) / (imps_i + 20) over all past events
  3 g_i2i_first     A = the scored event's first min(4, h_len) history items (by h_ts; own history, allowed); for candidate j:
                    log1p( mean_{a in A, n(a)>0} [ co(a, j) / n(a) ] / (n(j) / N_active) ), counts of distinct users in the click
                    log < c with the TARGET USER EXCLUDED; -1 when A is empty or no a has n(a) > 0
  4 g_ictr_cold_grp item CTR among cold past events in [c - 24 h, c) of users in the target's exposure cluster (k-means 32 on unit
                    user profiles = mean SVD item factor of the user's impressions < c; the target profile adds its own slate, as
                    the expo family), smoothed toward g_ictr_cold with m = 10
  5 g_pany_cold     P(has click) among past events in the same (h_len bucket {0,1,2,3-4,5-9,10-19,20+}, pre-imp bucket {0,1-30,31+},
                    time bucket) cell, m = 50 toward the h_len bucket's rate; pre-imp = the user's train impressions before the event
                    (past events) / before min(event, c) (scored rows)
  6 g_warm_rate     the user's warm-up clicks (deduped history (item, ts) with h_ts < T0) / max(1, span in days); -1 when none
  MODE=val|final NT=16 python box/box4_r58_cold.py
"""
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.cluster import KMeans

t0 = time.time(); log = lambda *a: print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)
MODE = os.environ["MODE"]; DIR = os.environ.get("DIR", "box/work/k24"); OUTD = os.environ.get("OUTD", "box/work/r58")
os.makedirs(OUTD, exist_ok=True)
T0, DAY, NU, NI, K = 1737331200, 86400, 54456, 50000, 24
NTR, TEST_DAY = (3, 4) if MODE == "val" else (6, 7)
pre_ = "v_" if MODE == "val" else "final_"
Rtr = np.load(f"{DIR}/{pre_}Rtr.npy").astype(np.int64); Rte = np.load(f"{DIR}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy").astype(np.int64)
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
D = {"T": {k: T[k] for k in T.files}, "E": {k: E[k] for k in E.files}}
for Z in D.values():
    Z["hlen"] = np.diff(Z["h_off"]).astype(np.int64); Z["r_ts"] = Z["e_ts"][Z["r_ev"]]
TT = D["T"]; r_ts, r_u, r_i, r_y, r_ev = TT["r_ts"], TT["r_user"].astype(np.int64), TT["r_item"].astype(np.int64), TT["r_click"].astype(bool), TT["r_ev"]
ets = r_ts[Rtr]; blk = np.zeros(len(Rtr), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR + 1)), "cache blocks"
# all history entries (train + eval): user, item, ts
HU = np.r_[np.repeat(TT["e_user"], TT["hlen"]), np.repeat(D["E"]["e_user"], D["E"]["hlen"])].astype(np.int64)
HI = np.r_[TT["h_item"], D["E"]["h_item"]].astype(np.int64); HT = np.r_[TT["h_ts"], D["E"]["h_ts"]]
# event-level train arrays
ev_u = TT["e_user"].astype(np.int64); ev_ts = TT["e_ts"]; ev_tb = TT["e_tb"].astype(np.int64); ev_hl = TT["hlen"]
ev_any = np.zeros(len(ev_ts), bool); np.logical_or.at(ev_any, r_ev, r_y)
# pre-imp of each past train event: the user's train impressions (rows) before the event = 10 x earlier events of that user
o = np.lexsort((ev_ts, ev_u)); rank = np.empty(len(o), np.int64)
st = np.r_[0, np.flatnonzero(np.diff(ev_u[o]) != 0) + 1]; cnt = np.diff(np.r_[st, len(o)])
rank[o] = np.arange(len(o)) - np.repeat(st, cnt)
# ties at the same timestamp: count only strictly earlier events
ev_pre = np.empty(len(o), np.int64)
key_ts = ev_u[o] * (1 << 31) + (ev_ts[o] - T0 + 10 * DAY)
first_same = np.r_[0, np.flatnonzero(np.diff(key_ts) != 0) + 1]; rep_same = np.diff(np.r_[first_same, len(o)])
ev_pre[o] = 10 * (np.repeat(first_same, rep_same) - np.repeat(st, cnt)[np.arange(len(o))])
HLB = np.array([0, 1, 2, 3, 3] + [4] * 5 + [5] * 10)                  # h_len 0,1,2,3-4,5-9,10-19 ; 20+ -> 6
hlb = lambda h: np.where(h >= 20, 6, HLB[np.minimum(h, 19)])
pib = lambda n: np.where(n == 0, 0, np.where(n <= 30, 1, 2))
# warm-up rate (col 6), user-level, h_ts < T0 only
wm = HT < T0; wk = np.unique(np.stack([HU[wm], HI[wm], HT[wm]], 1), axis=0)
wn = np.bincount(wk[:, 0], minlength=NU).astype(float)
wmin = np.full(NU, np.inf); wmax = np.full(NU, -np.inf); np.minimum.at(wmin, wk[:, 0], wk[:, 2]); np.maximum.at(wmax, wk[:, 0], wk[:, 2])
warm_rate = np.where(wn > 0, wn / np.maximum(1.0, (wmax - wmin) / DAY), -1.0)
log(f"{MODE}: train rows {len(Rtr):,} ({NTR} blocks), test rows {len(Rte):,}; warm-up users {(wn > 0).sum():,}")


def at_cut(c, src, R):
    """Columns for rows R of dataset src ('T' or 'E'), all evidence < c."""
    Z = D[src]; ru, ri, rev = Z["r_user"][R].astype(np.int64), Z["r_item"][R].astype(np.int64), Z["r_ev"][R]
    assert Z["r_ts"][R].min() >= c, "scored rows before their cutoff"
    past = np.flatnonzero(r_ts < c); pe = np.flatnonzero(ev_ts < c); assert r_ts[past].max() < c and ev_ts[pe].max() < c
    pu, pi, py = r_u[past], r_i[past], r_y[past]; cold = ev_hl[r_ev[past]] <= 4
    # 1-2 item CTRs
    ci = np.bincount(pi[cold], weights=py[cold], minlength=NI); ni = np.bincount(pi[cold], minlength=NI)
    p0c = ci.sum() / ni.sum(); g1 = (ci + 20 * p0c) / (ni + 20)
    ca = np.bincount(pi, weights=py, minlength=NI); na = np.bincount(pi, minlength=NI)
    p0a = ca.sum() / na.sum(); ism = (ca + 20 * p0a) / (na + 20); g2 = np.log(g1 / ism)
    # 3 co-click lift from the event's first history items, target user excluded
    hm = HT < c; lk = np.unique(np.r_[HU[hm] * NI + HI[hm], pu[py] * NI + pi[py]])
    M = sp.csr_matrix((np.ones(len(lk), np.float32), (lk // NI, lk % NI)), shape=(NU, NI))
    n_i = np.asarray(M.sum(0)).ravel(); n_act = int((np.asarray(M.sum(1)).ravel() > 0).sum())
    G = (M.T @ M).tocoo(); gk = G.row.astype(np.int64) * NI + G.col; go = np.argsort(gk); gk, gv = gk[go], G.data[go]; del G
    def look(keys, K_, V_):
        p = np.minimum(np.searchsorted(K_, keys), len(K_) - 1); return np.where(K_[p] == keys, V_[p], 0)
    def has(u_, i_):
        k_ = u_ * NI + i_; p = np.minimum(np.searchsorted(lk, k_), len(lk) - 1); return (lk[p] == k_).astype(np.float64)
    evs, inv = np.unique(rev, return_inverse=True)
    ho = Z["h_off"]; firsts = np.full((len(evs), 4), -1, np.int64)
    for k, e in enumerate(evs):
        a, b = ho[e], ho[e + 1]
        if b > a:
            h = Z["h_item"][a:b][np.argsort(Z["h_ts"][a:b], kind="stable")][:4]; firsts[k, :len(h)] = h
    num = np.zeros(len(R)); den = np.zeros(len(R))
    for s in range(4):
        a_ = firsts[inv, s]; ok = a_ >= 0; a0 = np.where(ok, a_, 0)
        na_ = n_i[a0] - has(ru, a0); co = look(a0 * NI + ri, gk, gv) - has(ru, a0) * has(ru, ri)
        v = ok & (na_ > 0); num += np.where(v, co / np.maximum(na_, 1), 0); den += v
    nj = n_i[ri] - has(ru, ri)
    g3 = np.where(den > 0, np.log1p((num / np.maximum(den, 1)) / np.maximum(nj / n_act, 1e-9)), -1.0)
    # 4 exposure cluster CTR among cold events in the last 24 h
    ik = np.unique(pu * NI + pi); B = sp.csr_matrix((np.ones(len(ik), np.float32), (ik // NI, ik % NI)), shape=(NU, NI))
    rr = np.asarray(B.sum(1)).ravel(); cc = np.asarray(B.sum(0)).ravel()
    Bn = sp.diags(1 / np.maximum(rr, 1) ** 0.5) @ B @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
    _, sv, Vt = svds(Bn.astype(np.float64), k=K, random_state=0); oo = np.argsort(-sv); Fi = Vt[oo].T * np.sqrt(sv[oo])
    Fi = Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)
    nb = np.bincount(pu, minlength=NU).astype(float); Pb = np.zeros((NU, K)); np.add.at(Pb, pu, Fi[pi])
    unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
    prof = unit(Pb[:, 1:] / np.maximum(nb, 1)[:, None]); act = np.flatnonzero(nb > 0)
    sub = np.random.default_rng(0).choice(act, min(20000, len(act)), replace=False)
    km = KMeans(32, n_init=3, random_state=0).fit(prof[sub]); Cn = unit(km.cluster_centers_)
    lab_u = (prof @ Cn.T).argmax(1)
    own = np.zeros((len(evs), K)); np.add.at(own, inv, Fi[ri]); eu_ = np.zeros(len(evs), np.int64); eu_[inv] = ru
    tprof = unit((Pb[eu_, 1:] + own[:, 1:]) / (nb[eu_] + 10)[:, None]); tlab = (tprof @ Cn.T).argmax(1)[inv]
    rec = cold & (r_ts[past] >= c - DAY)
    cg = np.zeros((32, NI)); ng = np.zeros((32, NI))
    np.add.at(cg, (lab_u[pu[rec]], pi[rec]), py[rec]); np.add.at(ng, (lab_u[pu[rec]], pi[rec]), 1.0)
    g4 = (cg[tlab, ri] + 10 * g1[ri]) / (ng[tlab, ri] + 10)
    # 5 has-click rate per (h_len bucket, pre-imp bucket, time bucket) cell
    hb_p, pb_p, tb_p = hlb(ev_hl[pe]), pib(ev_pre[pe]), ev_tb[pe]; NTB = int(max(ev_tb.max(), Z["e_tb"].max())) + 1
    cell = (hb_p * 3 + pb_p) * NTB + tb_p
    cy = np.bincount(cell, weights=ev_any[pe], minlength=21 * NTB); cn = np.bincount(cell, minlength=21 * NTB)
    hy = np.bincount(hb_p, weights=ev_any[pe], minlength=7); hn = np.bincount(hb_p, minlength=7); hr = (hy + 1) / (hn + 2)
    # scored rows: pre-imp = the user's train impressions before min(event ts, c)
    e_ts_r = Z["e_ts"][rev]; lim = np.minimum(e_ts_r, c)
    tu_o = np.lexsort((r_ts, r_u)); key_u = r_u[tu_o] * (1 << 31) + (r_ts[tu_o] - T0 + 10 * DAY)
    preimp = np.searchsorted(key_u, ru * (1 << 31) + (lim - T0 + 10 * DAY)) - np.searchsorted(key_u, ru * (1 << 31))
    hb_t = hlb(Z["hlen"][rev]); cell_t = (hb_t * 3 + pib(preimp)) * NTB + Z["e_tb"][rev].astype(np.int64)
    g5 = (cy[cell_t] + 50 * hr[hb_t]) / (cn[cell_t] + 50)
    g6 = warm_rate[ru]
    F = np.column_stack([g1[ri], g2[ri], g3, g4, g5, g6]).astype(np.float32)
    log(f"  cut {c} ({src}, {len(R):,} rows): p0 cold {p0c:.4f} all {p0a:.4f}; i2i -1 share {(g3 < 0).mean():.3f}; "
        f"click log {len(lk):,} cells, co-pairs {len(gk):,}; cold 24h events {int(rec.sum() // 10):,}; col means "
        + " ".join(f"{v:.4f}" for v in F.mean(0)))
    return F


names = ["g_ictr_cold", "g_ictr_cold_lr", "g_i2i_first", "g_ictr_cold_grp", "g_pany_cold", "g_warm_rate"]
Ftr = np.zeros((len(Rtr), 6), np.float32)
for d in range(1, NTR + 1):
    m = np.flatnonzero(blk == d); Ftr[m] = at_cut(T0 + d * DAY, "T", Rtr[m])
Ate = at_cut(T0 + TEST_DAY * DAY, "T" if MODE == "val" else "E", Rte)
assert np.isfinite(Ftr).all() and np.isfinite(Ate).all()
np.savez(f"{OUTD}/cold_{MODE}.npz", Ftr=Ftr, Ate=Ate, names=np.array(names), Rtr=Rtr, Rte=Rte, mode=MODE)
log(f"R58_OK {MODE} -> {OUTD}/cold_{MODE}.npz Ftr {Ftr.shape} Ate {Ate.shape}")
