#!/usr/bin/env python3
"""magpie error audit (3 Nov): where does combo6 (box2_a2_combo6, board 0.832191) lose global AUC on VAL_DAY=4?

Analysis only, no training. Inputs (all aligned to the r6_rg pool's va_rowidx order):
  combo6 / a2 val scores: box2_a2_combos_va.zip (release box-results), extracted dir = ZIPDIR
  J18 single model:       box2_j18g6x_va.npy + box2_j18g6_Rva.npy (release box-results) in DLDIR
  pool:                   r6_rg pool fixed-weight rank blend (tools/loop/mg_gate.py W0)
  twin ceiling:           data_twin_real/{train,eval,truth}.npz (beta 4.7 twin, same timeline/slates, simulated clicks):
                          true p on the same val rows, cohorts recomputed on the twin's own clicks/histories.
Cohorts (C4 = 1737676800, only pre-C4 information except the event's own history):
  h_len, user pre-C4 impressions, candidate item pre-C4 clicks, repeat vs fresh, delay, exposure-group concentration
  (user's top-group share of pre-C4 impressions over 20 exposure groups = box3 G5/G6 recipe: SVD-24 of the normalised
  pre-C4 user x item impression matrix, k-means K20 on dims 1..19 of the top-8000 items), candidate in user's top
  exposure group, has-click event.
Metrics per cohort x model: row share, pair share (half-attribution: each pos/neg pair counts 1/2 to the positive's
cohort and 1/2 to the negative's), within-cohort global AUC (both rows in the cohort), attributed AUC, loss share /
pair share, within-slate AUC (pos-anchored pairs in clicked events), and the full pos-cohort x neg-cohort cell table.

  python -P tools/loop/mg_error_audit.py      (env: ZIPDIR, DLDIR, POOL, TWIN, OUT)
"""
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import rankdata
from sklearn.cluster import KMeans

t0 = time.time()
say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
C4 = 1737676800
DL = os.environ.get("DLDIR", "audit_dl/dl1")
ZD = os.environ.get("ZIPDIR", f"{DL}/ex")
POOL = os.environ.get("POOL", "C:/Users/luka/magpie_pool/pool_r6_rg.npz")
TWIN = os.environ.get("TWIN", "C:/Users/luka/Documents/2026 Huawei TechArena/data_twin_real")
OUT = os.environ.get("OUT", "audit_dl/audit_out.json")

# ------------------------------------------------------------------ scores, aligned to pool order
Z = np.load(POOL, allow_pickle=False)
y = Z["y_va"].astype(np.int8); ri = Z["va_rowidx"].astype(np.int64); n = len(y)
W0 = {'tsfx24g': 1, 'mnlx_lsf_k24_seed0': 4, 'mnlx_tsf_k16_seed0': 5, 'mnlx_tsf_k20_seed0': 3, 'mnlx_warm_k12_seed0': 2,
      'tsfxw14g': 1, 'tsfx20g': 2, 'tsfx16g': 8, 'lsfx24g': 6, 'rglgb': 16}
rk = lambda v: rankdata(v) / len(v)
pool = rk(sum(w * rk(Z[f"va_{k}"].astype(np.float64)) for k, w in W0.items()))


def align(va, rva):
    pos = pd.Series(np.arange(len(rva)), index=rva)
    idx = pos.reindex(ri).values
    assert not np.isnan(idx).any(), "pool rows missing"
    return va[idx.astype(np.int64)].astype(np.float64)


zri = np.load(f"{ZD}/va_rowidx.npy", allow_pickle=False).astype(np.int64)
M = {"combo6": align(np.load(f"{ZD}/combo6_va.npy", allow_pickle=False).ravel(), zri),
     "a2": align(np.load(f"{ZD}/a2_va.npy", allow_pickle=False).ravel(), zri),
     "J18": align(np.load(f"{DL}/box2_j18g6x_va.npy", allow_pickle=False).ravel(),
                  np.load(f"{DL}/box2_j18g6_Rva.npy", allow_pickle=False).ravel().astype(np.int64)),
     "pool": pool}
say("zip rowidx == pool rowidx:", bool(np.array_equal(zri, ri)))


# ------------------------------------------------------------------ AUC machinery
def cell_table(s, y, g, K):
    """correct-pair counts C[a,b] (pos in cohort a, neg in cohort b; ties 1/2) and pair counts P[a,b]."""
    C = np.zeros((K, K)); P = np.zeros((K, K))
    negs = [np.sort(s[(y == 0) & (g == b)]) for b in range(K)]
    for a in range(K):
        sp_ = s[(y == 1) & (g == a)]
        for b in range(K):
            nb = negs[b]
            lo = np.searchsorted(nb, sp_, "left"); hi = np.searchsorted(nb, sp_, "right")
            C[a, b] = lo.sum() + 0.5 * (hi - lo).sum(); P[a, b] = len(sp_) * len(nb)
    return C, P


ev10 = np.arange(n) // 10


def within_slate(s, y, rowmask):
    """pos-anchored within-event AUC: positives in rowmask vs all negatives of the same event (ties 1/2)."""
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10).astype(bool); Mk = rowmask.reshape(-1, 10)
    num = 0.0; den = 0.0; per_ev_num = np.zeros(len(S)); per_ev_den = np.zeros(len(S))
    for j in range(10):
        pj = Y[:, j] & Mk[:, j]
        if not pj.any():
            continue
        sj = S[:, j:j + 1]
        below = ((S < sj) & ~Y).sum(1) + 0.5 * ((S == sj) & ~Y).sum(1)
        nn = (~Y).sum(1)
        per_ev_num += np.where(pj, below, 0); per_ev_den += np.where(pj, nn, 0)
    num, den = per_ev_num.sum(), per_ev_den.sum()
    return (num / den if den else np.nan), per_ev_num, per_ev_den


# ------------------------------------------------------------------ cohorts
def build_cohorts(DD, yv, expo=None):
    T = np.load(f"{DD}/train.npz", allow_pickle=False); E = np.load(f"{DD}/eval.npz", allow_pickle=False)
    r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"], T["r_item"], T["r_click"]
    e_user, e_ts, h_off, h_item, h_ts = T["e_user"], T["e_ts"], T["h_off"], T["h_item"], T["h_ts"]
    NU, NI = 54456, 50000
    ev = r_ev[ri]; vu = r_user[ri].astype(np.int64); vi = r_item[ri].astype(np.int64)
    assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "pool rows not event-contiguous"
    if yv is None:
        yv = r_click[ri].astype(np.int8)
    pre = (e_ts < C4)[r_ev]
    hl = np.diff(h_off)[ev]
    # user pre-C4 impressions (with multiplicity)
    uimp = np.bincount(r_user[pre], minlength=NU)[vu]
    # item pre-C4 clicks: train labels + train/eval histories, < C4, dedup by (user, item, ts)
    hu = np.r_[np.repeat(e_user, np.diff(h_off)), np.repeat(E["e_user"], np.diff(E["h_off"]))]
    hi = np.r_[h_item, E["h_item"]]; ht = np.r_[h_ts, E["h_ts"]]; hk = ht < C4; ck = pre & (r_click == 1)
    cl = pd.DataFrame({"u": np.r_[hu[hk], r_user[ck]], "i": np.r_[hi[hk], r_item[ck]],
                       "t": np.r_[ht[hk], e_ts[r_ev[ck]]]}).drop_duplicates()
    iclk = np.bincount(cl.i.values, minlength=NI)[vi]
    del hu, hi, ht, hk, cl
    # repeat: candidate in the event's own history
    lens = np.diff(h_off)[ev[::10]]
    hidx = np.concatenate([np.arange(h_off[e], h_off[e + 1]) for e in ev[::10]])
    hkey = np.repeat(np.arange(len(lens)), lens).astype(np.int64) * NI + h_item[hidx]
    rep = np.isin(np.repeat(np.arange(len(lens)), 10).astype(np.int64) * NI + vi, hkey)
    delay = (e_ts[ev] - C4) / 3600.0
    hasclk = np.repeat(yv.reshape(-1, 10).sum(1) > 0, 10)
    if expo is None:   # exposure groups from pre-C4 impressions (identical slates in twin and real)
        bu, bi = r_user[pre].astype(np.int64), r_item[pre].astype(np.int64)
        key = np.unique(bu * NI + bi); Lu, Li = key // NI, key % NI
        Mx = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
        r = np.asarray(Mx.sum(1)).ravel(); cc = np.asarray(Mx.sum(0)).ravel()
        Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ Mx @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
        _, s_, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); o = np.argsort(-s_)
        Fi = Vt[o].T * np.sqrt(s_[o]); Fi = Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)
        top = np.argsort(-np.bincount(bi, minlength=NI))[:8000]
        grp = KMeans(20, n_init=4, random_state=0).fit(Fi[top, 1:20]).predict(Fi[:, 1:20])
        UG = np.zeros((NU, 20)); np.add.at(UG, (bu, grp[bi]), 1)
        tot = UG.sum(1); topshare = np.where(tot > 0, UG.max(1) / np.maximum(tot, 1), np.nan)
        topg = UG.argmax(1)
        expo = dict(topshare=topshare[vu], cand_top=(grp[vi] == topg[vu]) & (tot[vu] > 0), grp=grp)
        say("exposure groups ready; group size range", np.bincount(grp).min(), np.bincount(grp).max())
    ts = expo["topshare"]
    q = np.nanquantile(ts[::10][~np.isnan(ts[::10])], [1 / 3, 2 / 3]) if expo.get("q") is None else expo["q"]
    expo["q"] = q
    uq = expo.get("uq")
    if uq is None:
        uq = np.quantile(uimp[::10][uimp[::10] > 0], [0.25, 0.5, 0.75]); expo["uq"] = uq

    def bins(x, edges, labels):
        return np.digitize(x, edges), labels
    C = {}
    C["h_len"] = (np.select([hl == 0, hl <= 4, hl <= 9], [0, 1, 2], 3), ["0", "1-4", "5-9", "10-20"])
    C["user_pre_imp"] = (np.where(uimp == 0, 0, 1 + np.digitize(uimp, uq)),
                         ["0", f"1-{int(uq[0])}", f"{int(uq[0])+1}-{int(uq[1])}", f"{int(uq[1])+1}-{int(uq[2])}", f">{int(uq[2])}"])
    C["item_pre_clk"] = (np.select([iclk == 0, iclk <= 2, iclk <= 5, iclk <= 10], [0, 1, 2, 3], 4), ["0", "1-2", "3-5", "6-10", "11+"])
    C["repeat"] = (rep.astype(int), ["fresh", "repeat"])
    C["delay"] = (np.select([delay < 6, delay < 24, delay < 48], [0, 1, 2], 3), ["0-6h", "6-24h", "24-48h", "48h+"])
    C["expo_conc"] = (np.where(np.isnan(ts), 0, 1 + np.digitize(np.nan_to_num(ts), q)),
                      ["no pre-imp", f"top<{q[0]:.2f}", f"mid", f"top>={q[1]:.2f}"])
    C["cand_in_top_group"] = (expo["cand_top"].astype(int), ["other group", "user's top group"])
    C["has_click"] = (hasclk.astype(int), ["no-click event", "click event"])
    return C, yv, expo


def audit(C, yv, scores):
    res = {}
    for cname, (g, labels) in C.items():
        K = len(labels); rows = []
        for m, s in scores.items():
            Cc, Pc = cell_table(s, yv, g, K)
            totP = Pc.sum(); totL = (Pc - Cc).sum(); gauc = Cc.sum() / totP
            for a in range(K):
                attP = 0.5 * (Pc[a, :].sum() + Pc[:, a].sum()); attC = 0.5 * (Cc[a, :].sum() + Cc[:, a].sum())
                wa, _, _ = within_slate(s, yv, g == a)
                rows.append(dict(cohort=cname, bin=labels[a], model=m, row_share=float((g == a).mean()),
                                 pos=int(((g == a) & (yv == 1)).sum()),
                                 pair_share=float(attP / totP), loss_share=float((attP - attC) / totL),
                                 ratio=float(((attP - attC) / totL) / (attP / totP)) if attP else np.nan,
                                 auc_att=float(attC / attP) if attP else np.nan,
                                 auc_in=float(Cc[a, a] / Pc[a, a]) if Pc[a, a] else np.nan,
                                 within_pairs_share=float(Pc[a, a] / totP), within_slate=float(wa), global_auc=float(gauc)))
            if m == list(scores)[0]:
                res[f"{cname}__cells"] = dict(labels=labels, auc=(Cc / np.maximum(Pc, 1)).round(5).tolist(),
                                              pair_share=(Pc / totP).round(5).tolist(), loss_share=((Pc - Cc) / totL).round(5).tolist())
        res[cname] = rows
    return res


C, _, expo = build_cohorts("data", y)
say("real cohorts ready")
if os.environ.get("TWIN_PIPE"):   # CYCLE2b H0: our light pipeline on the twin (same rows, twin clicks) vs combo6 on real
    from sklearn.metrics import roc_auc_score as auc_
    vp = np.load(os.environ["TWIN_PIPE"], allow_pickle=False)
    vrows = vp["rows"].ravel().astype(np.int64)
    tp = align(vp["p"].ravel().astype(np.float64), vrows)
    ptrue = np.load(f"{TWIN}/truth.npz", allow_pickle=False)["p_train"][ri].astype(np.float64)
    Ct, yt, _ = build_cohorts(TWIN, None, expo)
    assert np.array_equal(align(vp["y"].ravel().astype(np.float64), vrows).astype(np.int8), yt)
    keys = ("h_len", "item_pre_clk", "user_pre_imp", "repeat")
    Rr = audit({k: C[k] for k in keys}, y, {"combo6": M["combo6"]})
    Tt = audit({k: Ct[k] for k in keys}, yt, {"twin_pipe": tp, "twin_true_p": ptrue})
    for k, s in (("real combo6", M["combo6"]), ("twin pipe", tp), ("twin true p", ptrue)):
        yy = y if k.startswith("real") else yt
        print(f"{k:12s} global AUC {auc_(yy, s):.5f} within-slate {within_slate(s, yy, np.ones(n, bool))[0]:.5f}")
    for cname in keys:
        print(f"\n== {cname}: bin | rows real/twin | ratio real c6 / twin pipe / twin true | in-cohort AUC | within-slate")
        a, b = pd.DataFrame(Rr[cname]), pd.DataFrame(Tt[cname])
        for lab in a.bin.unique():
            r = a[a.bin == lab].iloc[0]
            tq = b[(b.bin == lab) & (b.model == "twin_pipe")].iloc[0]; tt = b[(b.bin == lab) & (b.model == "twin_true_p")].iloc[0]
            print(f"  {lab:10s} {r.row_share:.3f}/{tq.row_share:.3f} | {r.ratio:.3f} / {tq.ratio:.3f} / {tt.ratio:.3f} | "
                  f"{r.auc_in:.4f} / {tq.auc_in:.4f} / {tt.auc_in:.4f} | {r.within_slate:.4f} / {tq.within_slate:.4f} / {tt.within_slate:.4f}")
        print("  real combo6 cell AUC:", Rr[f"{cname}__cells"]["auc"])
        print("  twin pipe cell AUC:  ", Tt[f"{cname}__cells"]["auc"])
    # H0c eval shares: eval rows with h_len <= 4; eval candidates with <= 5 (u, i, ts)-deduped clicks before C7
    T_ = np.load("data/train.npz", allow_pickle=False); E_ = np.load("data/eval.npz", allow_pickle=False)
    C7 = int(E_["e_ts"].min())
    assert T_["e_ts"].max() < C7
    hl_e = np.diff(E_["h_off"])[E_["r_ev"]]
    hu_ = np.r_[np.repeat(T_["e_user"], np.diff(T_["h_off"])), np.repeat(E_["e_user"], np.diff(E_["h_off"]))]
    hi_ = np.r_[T_["h_item"], E_["h_item"]]; ht_ = np.r_[T_["h_ts"], E_["h_ts"]]; k_ = ht_ < C7; c_ = T_["r_click"] == 1
    cl7 = pd.DataFrame({"u": np.r_[hu_[k_], T_["r_user"][c_]], "i": np.r_[hi_[k_], T_["r_item"][c_]],
                        "t": np.r_[ht_[k_], T_["e_ts"][T_["r_ev"][c_]]]}).drop_duplicates()
    icl7 = np.bincount(cl7.i.values, minlength=50000)[E_["r_item"]]
    print(f"\nH0c eval shares: rows h_len<=4 {(hl_e <= 4).mean():.4f} (h_len 0 {(hl_e == 0).mean():.4f}); "
          f"candidates <=5 pre-C7 clicks {(icl7 <= 5).mean():.4f}")
    print(f"     val (pool rows) shares: h_len<=4 {(C['h_len'][0] <= 1).mean():.4f}; item_pre_clk<=5 {(C['item_pre_clk'][0] <= 2).mean():.4f}")
    raise SystemExit
if os.environ.get("FAM") == "1":   # per-family within-slate / in-cohort AUC on the weak cohorts (pool families + J18/combo6)
    fams = {k: Z[f"va_{k}"].astype(np.float64) for k in W0}; fams.update(M)
    for cname, bins_ in [("h_len", [1, 3]), ("user_pre_imp", [0, 1]), ("item_pre_clk", [1, 2, 4]), ("repeat", [1]),
                         ("cand_in_top_group", [0, 1])]:
        g, labels = C[cname]
        for b in bins_:
            line = []
            for k, s in fams.items():
                Cc, Pc = cell_table(s, y, (g == b).astype(int), 2)
                line.append(f"{k}={within_slate(s, y, g == b)[0]:.4f}/{Cc[1, 1] / Pc[1, 1]:.4f}")
            print(f"FAM {cname}={labels[b]}: (within-slate/in-cohort AUC) " + "  ".join(line), flush=True)
    raise SystemExit
if os.environ.get("MIX") == "1":   # row-segment-gated mix: combo6 with one other family, weight per segment vs one global w
    from sklearn.metrics import roc_auc_score
    nE = n // 10; rng = np.random.default_rng(0); halves = []
    for rep in range(2):
        h = np.repeat(rng.random(nE) < 0.5, 10); halves += [h, ~h]
    rc = rk(M["combo6"]); grid = np.round(np.arange(0, 0.51, 0.05), 2)
    segs = {"cand_in_top_group": C["cand_in_top_group"][0], "h_len<=4": (C["h_len"][0] <= 1).astype(int),
            "item_pre_clk<=5": (C["item_pre_clk"][0] <= 2).astype(int), "repeat": C["repeat"][0]}
    for oth in ["rglgb", "J18", "pool"]:
        ro = rk(Z[f"va_{oth}"].astype(np.float64)) if oth in W0 else rk(M[oth])
        for sn, g in segs.items():
            dg, ds = [], []
            for tr in halves:
                te = ~tr
                f = lambda w, m: roc_auc_score(y[m], (1 - w[g[m]]) * rc[m] + w[g[m]] * ro[m])
                wg = max(grid, key=lambda v: f(np.array([v, v]), tr)); w = np.array([wg, wg])
                for _ in range(2):
                    for b in (0, 1):
                        def fb(v, b=b):
                            ww = w.copy(); ww[b] = v; return f(ww, tr)
                        w[b] = max(grid, key=fb)
                base = roc_auc_score(y[te], rc[te])
                dg.append(f(np.array([wg, wg]), te) - base); ds.append(f(w, te) - f(np.array([wg, wg]), te))
            dg, ds = np.array(dg), np.array(ds)
            print(f"MIX combo6+{oth:6s} by {sn:18s}: global-w vs combo6 {dg.mean():+.5f} | segment-w vs global-w {ds.mean():+.5f} "
                  f"folds {np.round(ds, 5)} ({(ds > 0).sum()}/4)", flush=True)
    raise SystemExit
for k, s in M.items():
    Cc, Pc = cell_table(s, y, np.zeros(n, int), 1)
    say(f"{k}: global AUC {Cc.sum()/Pc.sum():.5f}  within-slate {within_slate(s, y, np.ones(n, bool))[0]:.5f}")
R = audit(C, y, M)
say("real audit done")

# SE of combo6 - J18 within-slate difference per cohort (event bootstrap via per-event sums)
SE = {}
for cname, (g, labels) in C.items():
    for a, lab in enumerate(labels):
        _, n1, d1 = within_slate(M["combo6"], y, g == a); _, n2, d2 = within_slate(M["J18"], y, g == a)
        _, n3, d3 = within_slate(M["pool"], y, g == a)
        ok = d1 > 0; m_ = ok.sum()
        if m_ < 30:
            continue
        rng = np.random.default_rng(0); bs = []; bs2 = []
        idx = np.flatnonzero(ok)
        for _ in range(200):
            b = idx[rng.integers(0, m_, m_)]
            bs.append(n1[b].sum() / d1[b].sum() - n2[b].sum() / d2[b].sum())
            bs2.append(n1[b].sum() / d1[b].sum() - n3[b].sum() / d3[b].sum())
        SE[f"{cname}|{lab}"] = dict(d_c6_j18=float(n1[ok].sum() / d1[ok].sum() - n2[ok].sum() / d2[ok].sum()), se=float(np.std(bs)),
                                    d_c6_pool=float(n1[ok].sum() / d1[ok].sum() - n3[ok].sum() / d3[ok].sum()), se_pool=float(np.std(bs2)))
say("bootstrap done")

# ------------------------------------------------------------------ twin ceiling: true p on the same rows of the twin
TR = {}
if os.path.exists(f"{TWIN}/truth.npz"):
    tz = np.load(f"{TWIN}/truth.npz", allow_pickle=False); ptrue = tz["p_train"][ri].astype(np.float64)
    Ct, yt, _ = build_cohorts(TWIN, None, expo)
    say(f"twin val rows: click rate {yt.mean():.4f} (real {y.mean():.4f})")
    TR = audit(Ct, yt, {"twin_true_p": ptrue})
    say("twin audit done")

json.dump(dict(real=R, twin=TR, se=SE), open(OUT, "w"), indent=0)

# ------------------------------------------------------------------ print tables
for cname in C:
    print(f"\n== {cname}")
    print(f"{'bin':20s} {'rows':>6s} {'pairs':>6s} {'loss':>6s} {'ratio':>6s} | {'AUCin c6':>8s} {'J18':>8s} {'pool':>8s} {'a2':>8s} | "
          f"{'att c6':>8s} | {'wslate c6':>9s} {'J18':>8s} {'pool':>8s} | {'twin in':>8s} {'twin ws':>8s} {'twin ratio':>10s}")
    rows = pd.DataFrame(R[cname])
    tw = pd.DataFrame(TR[cname]) if TR else None
    for lab in rows.bin.unique():
        r = rows[rows.bin == lab].set_index("model")
        c6 = r.loc["combo6"]
        t = tw[tw.bin == lab].iloc[0] if tw is not None and (tw.bin == lab).any() else None
        print(f"{lab:20s} {c6.row_share:6.3f} {c6.pair_share:6.3f} {c6.loss_share:6.3f} {c6.ratio:6.3f} | "
              f"{c6.auc_in:8.5f} {r.loc['J18'].auc_in:8.5f} {r.loc['pool'].auc_in:8.5f} {r.loc['a2'].auc_in:8.5f} | {c6.auc_att:8.5f} | "
              f"{c6.within_slate:9.5f} {r.loc['J18'].within_slate:8.5f} {r.loc['pool'].within_slate:8.5f} | "
              + (f"{t.auc_in:8.5f} {t.within_slate:8.5f} {t.ratio:10.3f}" if t is not None else ""))
    print("  combo6 cell AUC (pos cohort rows x neg cohort cols):", R[f"{cname}__cells"]["auc"])
    print("  combo6 cell loss share:", R[f"{cname}__cells"]["loss_share"])
    if TR:
        print("  twin true-p cell AUC:", TR[f"{cname}__cells"]["auc"])
        print("  twin true-p cell loss share:", TR[f"{cname}__cells"]["loss_share"])
        print("  twin pair share:", TR[f"{cname}__cells"]["pair_share"], "| real pair share:", R[f"{cname}__cells"]["pair_share"])
print("\nwithin-slate combo6 - J18 / - pool (bootstrap SE, 200 event resamples):")
for k, v in SE.items():
    print(f"  {k:40s} {v['d_c6_j18']:+.5f} ({v['se']:.5f})   {v['d_c6_pool']:+.5f} ({v['se_pool']:.5f})")

# ------------------------------------------------------------------ offset probes: is the cohort's LEVEL mis-set?
# combo6 -> probit of its rank; add one offset per cohort bin (bin 0 fixed), coordinate grid fit on one event half,
# scored on the other; 2 repeats x 2 halves = the gate's folds (rng seed 0). A pass would mean the cohort loss is a
# cross-event level error a cheap rider can fix; a fail means it is estimation (scores inside the cohort are noisy).
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
zc = norm.ppf(rankdata(M["combo6"]) / (n + 1))
nE = n // 10; rng = np.random.default_rng(0); halves = []
for rep in range(2):
    h = np.repeat(rng.random(nE) < 0.5, 10); halves += [h, ~h]
grid = np.round(np.arange(-0.6, 0.61, 0.05), 3)
PR = {}
print("\noffset probes on combo6 (held-out global AUC delta per fold; fitted offsets per bin):")
for cname in ["repeat", "item_pre_clk", "cand_in_top_group", "h_len", "user_pre_imp", "expo_conc", "delay"]:
    g, labels = C[cname]; K = len(labels); deltas = []; fits = []
    for tr in halves:
        te = ~tr; d = np.zeros(K)
        for _ in range(2):
            for b in range(1, K):
                best = None
                for v in grid:
                    dd = d.copy(); dd[b] = v
                    a = roc_auc_score(y[tr], zc[tr] + dd[g[tr]])
                    if best is None or a > best[0] + 1e-9:
                        best = (a, v)
                d[b] = best[1]
        deltas.append(roc_auc_score(y[te], zc[te] + d[g[te]]) - roc_auc_score(y[te], zc[te])); fits.append(d.round(2).tolist())
    dl = np.array(deltas); PR[cname] = dict(deltas=dl.tolist(), fits=fits)
    print(f"  {cname:18s} {dl.mean():+.5f} folds {np.round(dl, 5)} ({(dl > 0).sum()}/4 > 0)  offsets {fits}")
json.dump(dict(real=R, twin=TR, se=SE, probes=PR), open(OUT, "w"), indent=0)
say("done")
