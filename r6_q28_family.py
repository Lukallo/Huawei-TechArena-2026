#!/usr/bin/env python3
"""Round-6 (Track A, A3/A4) generalisation of r5b_q28_family.py: same family on any val cache / final cache dir.
  VAL_DIR=data/spec VAL_PRE=pt2tsn24_   val cache (Xtr/ytr/Rtr/Xva/Rva/yva/cols)
  FINAL_DIR=data FINAL_K=24             final cache dir (final_*; final_meta.txt must say K_SVD=FINAL_K)
  TAG=tsx24 ETAG=tsfx24                 outputs data/pt2{TAG}{arm}_pva_bag.npy, data/l1/{ETAG}{arm}_ev.npy,
                                        n* in data/r6_{TAG}_nstar.json (r5b's own json for the default TAG)
  ARMS=g   SEEDS=1,2                    arms (q, g) and LightGBM seeds per config
  VAL_DAY=4                             val mode: the test cutoff day of the val cache (c_te = T0 + VAL_DAY days)
  NSTAR_FROM=x.json NSTAR_MULT=1.0      val mode (Q30): bag at fixed rounds n*_json x MULT (rounded to 10) instead of
                                        the fold-chosen n*; held-out lines report both. Needs NMAX >= n* x MULT.
Defaults reproduce r5b_q28_family.py. Original docstring:
Q28 + Q31 + Q23 rebuild of the exposure GBDT family (tsf K24 cache + Q11's 38 exposure columns).

Q28 (round 8): bag members at their fold-chosen round count n* instead of the over-boosted 1500/1200 (val: members
trained to NMAX, raw scores kept every 10 rounds, n* per config picked on one event fold and scored on the other, 2x2
folds); final rounds = round(n* x 1.42). Q31: final mode asserts data/final_meta.txt says K_SVD=24. Q23 (optional
add-on): the 13 non-categorical two-level exposure columns (r5l_q23_feats.py definition), built per cutoff with the
same pre-cutoff-only rules. The learned bilinear (r5b_bilx_family.py) is NOT used: Q23/Q16 found it <= +0.00007 over
the bag (dead).
Arms: q = Q11 features at n* (-> tsfx24q), g = + Q23 columns at n* (-> tsfx24g).
  MODE=val   python r5b_q28_family.py   # -> data/pt2tsx24{q,g}_pva_bag.npy (+ Rva/yva), data/r5b_q28_nstar.json
  MODE=final python r5b_q28_family.py   # -> data/l1/tsfx24{q,g}_ev.npy
"""
import os
import time

import lightgbm as lgb
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from r5b_expo import exposure_feats, first_event_mask, NU, NI

t0 = time.time(); say = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
MODE = os.environ.get("MODE", "val"); NT = int(os.environ.get("N_THREADS", 8))
DAY, T0 = 86400, 1737331200; F32 = np.float32; K = 24
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
            dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200)]
VAL_DIR, VAL_PRE = os.environ.get("VAL_DIR", "data/spec"), os.environ.get("VAL_PRE", "pt2tsn24_")
FD, FK = os.environ.get("FINAL_DIR", "data"), os.environ.get("FINAL_K", "24")
TAG, ETAG = os.environ.get("TAG", "tsx24"), os.environ.get("ETAG", "tsfx24")
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "1,2").split(","))
NSJ = "data/r5b_q28_nstar.json" if TAG == "tsx24" else f"data/r6_{TAG}_nstar.json"
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
r_ts = T["e_ts"][T["r_ev"]]
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
if MODE == "val":
    D, PRE = VAL_DIR, VAL_PRE
    Xtr = np.load(f"{D}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{D}/{PRE}ytr.npy"); Rtr = np.load(f"{D}/{PRE}Rtr.npy")
    Xte = np.load(f"{D}/{PRE}Xva.npy"); Rte = np.load(f"{D}/{PRE}Rva.npy"); yte = np.load(f"{D}/{PRE}yva.npy")
    cols = open(f"{D}/{PRE}cols.txt").read().split(); scale = 1.0; c_te = T0 + int(os.environ.get("VAL_DAY", 4)) * DAY
    te_u, te_i, te_ts = T["r_user"][Rte], T["r_item"][Rte], r_ts[Rte]
else:
    meta = open(f"{FD}/final_meta.txt").read() if os.path.exists(f"{FD}/final_meta.txt") else ""
    assert meta.startswith(f"K_SVD={FK}\n"), f"Q31 guard: {FD}/final_* is not the K{FK} cache ({meta[:12]!r})"
    Xtr = np.load(f"{FD}/final_Xtr.npy", mmap_mode="r"); ytr = np.load(f"{FD}/final_ytr.npy"); Rtr = np.load(f"{FD}/final_Rtr.npy")
    Xte = np.load(f"{FD}/final_Xev.npy"); Rte = np.load(f"{FD}/final_Rev.npy"); yte = None
    assert (E["r_rowid"][Rte] == E["r_rowid"][np.load("data/final_Rev.npy")]).all(), "final_Rev order differs from data/"
    cols = open(f"{FD}/final_cols.txt").read().split(); scale = 1.1; c_te = T0 + 7 * DAY
    te_u, te_i, te_ts = E["r_user"][Rte], E["r_item"][Rte], E["e_ts"][E["r_ev"][Rte]]
cb = cols.index("postU_pclick")
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert ((ets >= T0 + blk * DAY)).all(), "a training row lies before its block's cutoff"
say(f"{MODE}: train rows {len(Rtr):,}, blocks {[(int(d), int((blk == d).sum())) for d in np.unique(blk)]}")


def core(c, tgt_u, tgt_i, first_mask, pw=0.5):
    """Item factors Fi and per-row (e_u, f_i), identical to r5b_expo.exposure_feats (same SVD, random_state=0)."""
    m = r_ts < c                                                    # leak check: base impressions strictly before c
    base_u = T["r_user"][m].astype(np.int64); base_i = T["r_item"][m].astype(np.int64)
    tgt_u = tgt_u.astype(np.int64); tgt_i = tgt_i.astype(np.int64)
    su = np.r_[base_u, tgt_u[first_mask]]; si = np.r_[base_i, tgt_i[first_mask]]
    key = np.unique(su * NI + si); Lu, Li = key // NI, key % NI
    M = sp.csr_matrix((np.ones(len(Lu), F32), (Lu, Li)), shape=(NU, NI))
    r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
    Mn = sp.diags(1 / np.maximum(r, 1) ** pw) @ M @ sp.diags(1 / np.maximum(cc, 1) ** pw)
    _, s, Vt = svds(Mn.astype(np.float64), k=K, random_state=0)
    o = np.argsort(-s); Fi = Vt[o].T * np.sqrt(s[o]); Fi = (Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9)).astype(F32)
    nb = np.bincount(base_u, minlength=NU).astype(F32)
    Pb = np.zeros((NU, K), F32); np.add.at(Pb, base_u, Fi[base_i])
    fi = Fi[tgt_i]; own = fi.reshape(-1, 10, K).sum(1)
    e_ev = (Pb[tgt_u.reshape(-1, 10)[:, 0]] + own) / (nb[tgt_u.reshape(-1, 10)[:, 0]] + 10)[:, None]
    return Fi, e_ev.astype(F32), fi.reshape(-1, 10, K)


# pre-cutoff clicks (history of train and eval events; label-free w.r.t. any target), for the Q23 group counts
_hu = np.r_[T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))],
            E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]].astype(np.int64)
_hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); _hts = np.r_[T["h_ts"], E["h_ts"]]
GC = ["g_lpi", "g_lpi_rel", "g_lpi_dmax", "g_exgrp", "g_exgrp_dmax", "g_exwin", "g_exwin_dmax", "g_exgrp_c",
      "g_exgrp_c_dmax", "g_exwin_c", "g_exwin_c_dmax", "g_nsame", "g_cosg"]


def q23(c, u, it, fm, KG=20):
    """r5l_q23_feats.py columns (minus the categorical g_grp) at cutoff c, for target rows in events of 10.
    Basis = core() (the Q11 definition); groups: k-means on the 8000 most-shown items (base + first target slates)."""
    from scipy.special import digamma
    from sklearn.cluster import KMeans
    Fi, e_ev, _ = core(c, u, it, fm)
    m = r_ts < c; bu = T["r_user"][m].astype(np.int64); bi = T["r_item"][m].astype(np.int64)
    it = it.astype(np.int64); ni = np.bincount(np.r_[bi, it[fm]], minlength=NI)
    unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
    G = unit(Fi[:, 1:])
    km = KMeans(KG, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
    lab = (G[:, :19] @ Cn.T).argmax(1)                              # every item gets a group (unseen ones too)
    w = ni.astype(np.float64)
    mg = np.stack([(w[lab == g, None] * Fi[lab == g, 1:]).sum(0) / max(w[lab == g].sum(), 1e-9)
                   for g in range(KG)]).astype(F32)
    pg = np.bincount(lab[bi], minlength=KG).astype(np.float64) + 1.0; pg /= pg.sum()
    Nug = np.zeros((NU, KG)); np.add.at(Nug, (bu, lab[bi]), 1.0)
    mh = _hts < c; hk = np.unique(_hu[mh] * NI + _hi[mh])          # pre-cutoff clicks only
    np.add.at(Nug, (hk // NI, lab[hk % NI]), 1.0)
    ue = u.reshape(-1, 10)[:, 0].astype(np.int64); ls = lab[it].reshape(-1, 10)
    own = np.zeros((len(ue), KG)); np.add.at(own, (np.repeat(np.arange(len(ue)), 10), ls.ravel()), 1.0)
    N = Nug[ue] + own; alpha = 5.0 * pg
    Elog = digamma(alpha[None] + N) - digamma(alpha.sum() + N.sum(1, keepdims=True))
    lpi = np.take_along_axis(Elog, ls, 1)
    F = {"g_lpi": lpi.ravel(), "g_lpi_rel": (lpi - np.log(pg)[ls]).ravel(),
         "g_lpi_dmax": (lpi - lpi.max(1, keepdims=True)).ravel()}
    e1 = np.repeat(e_ev[:, 1:], 10, 0); en = np.linalg.norm(e1, axis=1) + 1e-9
    grp = (e1 * mg[lab[it]]).sum(1); win = (e1 * (Fi[it, 1:] - mg[lab[it]])).sum(1)
    for nm, v in (("g_exgrp", grp), ("g_exwin", win), ("g_exgrp_c", grp / en), ("g_exwin_c", win / en)):
        F[nm] = v; vv = v.reshape(-1, 10); F[nm + "_dmax"] = (vv - vv.max(1, keepdims=True)).ravel()
    F["g_nsame"] = (ls[:, :, None] == ls[:, None, :]).sum(2).ravel()
    F["g_cosg"] = (unit(Fi[it, 1:]) * unit(mg)[lab[it]]).sum(1)
    return np.column_stack([F[k] for k in GC]).astype(F32)


fm_te = first_event_mask(te_u, te_ts)
Fte = exposure_feats(T["r_user"][r_ts < c_te], T["r_item"][r_ts < c_te], te_u, te_i, fm_te); names = sorted(Fte)
Ate = np.hstack([np.column_stack([Fte[k] for k in names]), q23(c_te, te_u, te_i, fm_te)]).astype(F32); del Fte
say("  features for the test cutoff")
Ftr = np.zeros((len(Rtr), len(names) + len(GC)), F32)
for d in np.unique(blk):
    m = np.flatnonzero(blk == d); rr = Rtr[m]; c = T0 + d * DAY
    u, i, ts = T["r_user"][rr], T["r_item"][rr], r_ts[rr]
    fm = first_event_mask(u, ts)
    Fd = exposure_feats(T["r_user"][r_ts < c], T["r_item"][r_ts < c], u, i, fm)
    Ftr[m, :len(names)] = np.column_stack([Fd[k] for k in names]); del Fd
    Ftr[m, len(names):] = q23(c, u, i, fm)
    say(f"  features for cutoff day {d}")
nq = len(names); names = names + GC
if yte is not None:
    yy = yte.reshape(-1, 10); hv = yy.sum(1) == 1
    for j, k in enumerate(GC):
        v = Ate[:, nq + j].reshape(-1, 10)[hv]; sc = v[yy[hv] == 1][:, None]
        say(f"  {k:15s} standalone within {(((v < sc).sum(1) + 0.5 * ((v == sc).sum(1) - 1)) / 9).mean():.4f}")
init_tr = np.empty(len(Rtr))
for s in range(0, len(Rtr), 500000):
    init_tr[s:s + 500000] = logit(np.asarray(Xtr[s:s + 500000, cb], dtype=np.float64))


class Seq(lgb.Sequence):
    def __init__(self, X, F, nf):
        self.X, self.F, self.nf, self.batch_size = X, F, nf, 200000

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return np.r_[self.X[idx], self.F[idx, :self.nf]].astype(np.float64)
        return np.hstack([np.asarray(self.X[idx], dtype=F32), self.F[idx][:, :self.nf]])


# Q28 (round 8): the production rounds (1500 / 1200 under the backbone init) are ~10x past the optimum. Members are
# trained to NMAX with raw scores kept every STEP rounds; n* per config is picked on one event fold and scored on the
# other (2 x 2 folds); final = round(n* x 1.42) (measured growth of the optimum per data doubling; final has 2.1x rows).
# Two arms: "q" = the tsfx24e feature set (Q28 alone), "g" = + the 13 non-categorical Q23 group columns.
import json
NMAX, STEP, GROW = int(os.environ.get("NMAX", 600)), 10, 1.42
GRID = np.arange(STEP, NMAX + 1, STEP)
nb = len(names) - len(GC)
ARMS = {a: {"q": nb, "g": len(names)}[a] for a in os.environ.get("ARMS", "q,g").split(",")}
OUTV = {a: f"pt2{TAG}{a}" for a in "qg"}; OUTE = {a: f"{ETAG}{a}" for a in "qg"}
init_te = logit(Xte[:, cb].astype(np.float64))
nst = json.load(open(NSJ)) if MODE == "final" else {}
NFIX = {}                                                           # Q30: fixed rounds n*_ref x MULT per arm/config
if MODE == "val" and os.environ.get("NSTAR_FROM"):
    _ref, _mu = json.load(open(os.environ["NSTAR_FROM"])), float(os.environ.get("NSTAR_MULT", 1.0))
    NFIX = {a: {int(ci): int(max(STEP, round(v * _mu / STEP) * STEP)) for ci, v in _ref[a].items()} for a in _ref}
    for a in NFIX:
        assert max(NFIX[a].values()) <= NMAX, f"NSTAR_FROM rounds {NFIX[a]} exceed NMAX={NMAX}: raise NMAX"
    say(f"fixed rounds from {os.environ['NSTAR_FROM']} x {_mu}: {NFIX}")
if MODE == "val":
    nE = len(yte) // 10; rng = np.random.default_rng(0); folds = []
    for rep in range(2):
        half = np.repeat(rng.random(nE) < 0.5, 10); folds += [half, ~half]
    REF = os.environ.get("REF_PRE", "data/pt2tsx24e")   # loop-wasabi: reference for the printed comparisons only
    if os.path.exists(f"{REF}_pva_bag.npy"):
        pe = np.load(f"{REF}_pva_bag.npy"); assert (np.load(f"{REF}_Rva.npy") == Rte).all()
    else:                                                # (no tsfx24e on this machine): the backbone logit instead
        pe = init_te; say(f"no {REF}_pva_bag.npy: the 'production tsfx24e' columns below are the backbone init")
for arm, nf in ARMS.items():
    dtr = lgb.Dataset(Seq(Xtr, Ftr, nf), ytr, init_score=init_tr, free_raw_data=True,
                      params={"num_threads": NT, "verbose": -1})
    dtr.construct()
    XT = np.hstack([Xte, Ate[:, :nf]])
    Z = {}                                                          # (cfg index, seed) -> raw scores on the grid
    for ci, cf in enumerate(BAG_CFGS):
        cf = dict(cf); cf.pop("n")
        for seed in SEEDS:
            prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                       num_threads=NT, seed=seed, **cf)
            if MODE == "val":
                mdl = lgb.train(prm, dtr, NMAX)
                zz = np.zeros((len(GRID), len(XT)), F32); acc = init_te.copy()
                for g, n in enumerate(GRID):
                    acc += mdl.predict(XT, raw_score=True, start_iteration=n - STEP, num_iteration=STEP); zz[g] = acc
                Z[ci, seed] = zz
                say(f"  [{arm}] cfg {ci} seed {seed}: AUC at 100/200/300/600 rounds "
                    + " ".join(f"{roc_auc_score(yte, zz[GRID.tolist().index(n)]):.5f}" for n in (100, 200, 300, 600) if n <= NMAX))
            else:
                n = int(round(nst[arm][str(ci)] * GROW))
                mdl = lgb.train(prm, dtr, n)
                Z[ci, seed] = mdl.predict(XT, raw_score=True) + init_te
                say(f"  [{arm}] cfg {ci} seed {seed}: final {n} rounds (n* {nst[arm][str(ci)]} x {GROW})")
            if arm == "g" and ci == 0 and seed == SEEDS[0]:
                imp = mdl.feature_importance("gain"); allc = cols + names[:nf]; order = np.argsort(-imp)
                say("  Q23 gain ranks:", {c: int(np.where(order == allc.index(c))[0][0]) for c in GC})
    del dtr
    if MODE == "final":
        p = sum(rankdata(Z[k]) for k in Z); p = p / p.max()
        os.makedirs("data/l1", exist_ok=True); np.save(f"data/l1/{OUTE[arm]}_ev.npy", p)
        say(f"wrote data/l1/{OUTE[arm]}_ev.npy ({len(p):,} rows, final_Rev order)"); continue

    def nstar(rows):
        return {ci: int(GRID[np.argmax([np.mean([roc_auc_score(yte[rows], Z[ci, s][g][rows]) for s in SEEDS])
                                         for g in range(len(GRID))])]) for ci in range(len(BAG_CFGS))}

    def bag(ns, mult=1):
        return sum(rankdata(Z[ci, s][min(int(ns[ci] * mult) // STEP - 1, len(GRID) - 1)]) for ci in ns for s in SEEDS)

    ho = {m: [] for m in (1, 2, 3)}; ref = []; hof = []
    for k, te in enumerate(folds):
        tr = ~te; ns = nstar(tr)
        for m in (1, 2, 3):
            ho[m].append(roc_auc_score(yte[te], bag(ns, m)[te]))
        ref.append(roc_auc_score(yte[te], pe[te]))
        if NFIX:
            hof.append(roc_auc_score(yte[te], bag(NFIX[arm])[te]))
        say(f"  [{arm}] fold {k}: n* {ns}, held-out bag n* {ho[1][-1]:.5f} 2n* {ho[2][-1]:.5f} 3n* {ho[3][-1]:.5f} "
            + (f"fixed {NFIX[arm]} {hof[-1]:.5f} " if NFIX else "") + f"| production tsfx24e {ref[-1]:.5f}")
    d = np.array(ho[1]) - np.array(ref)
    if NFIX:
        df = np.array(hof) - np.array(ref)
        say(f"[{arm}] HELD-OUT bag at fixed {NFIX[arm]}: {np.mean(hof):.5f} vs ref {np.mean(ref):.5f}: {df.mean():+.5f} "
            f"folds {np.round(df, 5)}")
    say(f"[{arm}] HELD-OUT bag at n*: {np.mean(ho[1]):.5f} (2n* {np.mean(ho[2]):.5f}, 3n* {np.mean(ho[3]):.5f}) vs "
        f"production tsfx24e {np.mean(ref):.5f}: {d.mean():+.5f} folds {np.round(d, 5)}")
    ns = nstar(np.ones(len(yte), bool)); nst[arm] = {str(c): v for c, v in ns.items()}
    if NFIX:
        ns = NFIX[arm]; say(f"  [{arm}] saved bag uses the fixed rounds {ns} (NSTAR_FROM), not the full-val n*")
    p = bag(ns); p = p / p.max()
    np.save(f"data/{OUTV[arm]}_pva_bag.npy", p)
    for nm, src in (("Rva", Rte), ("yva", yte)):
        np.save(f"data/{OUTV[arm]}_{nm}.npy", src)
    rows = [(rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel() for _ in range(200)]
    dd = [roc_auc_score(yte[r], p[r]) - roc_auc_score(yte[r], pe[r]) for r in rows]
    say(f"VAL [{arm}] full-val n* {ns}: bag {roc_auc_score(yte, p):.5f} vs tsfx24e {roc_auc_score(yte, pe):.5f}: "
        f"{np.mean(dd):+.5f} [{np.percentile(dd, 2.5):+.5f}, {np.percentile(dd, 97.5):+.5f}]")
    del Z
if MODE == "val":
    json.dump(nst, open(NSJ, "w")); say(f"n* saved to {NSJ}:", nst)
