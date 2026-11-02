#!/usr/bin/env python3
"""loop-magpie L11 step 2: box/family.py (claude-dev@0468ba9) copied unchanged except for one addition: L1's
signed-ALS columns (mg_l11_cols.py, one npz per cutoff) are joined BY ROW INDEX onto the production cache rows and
appended after the kept base columns, before the exposure columns. Everything else (cache, Q11 + Q23 exposure columns,
backbone init, bag configs, n* on the 600 grid, final n* x 1.42) is the box recipe.

  MODE=val   DIR=<val cache dir> PRE=v_ OUT=box/work/l11 L1DIR=data_l11 NAME=l11_bb python mg_l11_family.py
             -> OUT/fam_NAME_pva_bag.npy + OUT/fam_NAME_Rva.npy  (box/gate.py gate --val / --val-rows)
  MODE=final DIR=<final cache dir> OUT=... L1DIR=... NAME=l11_bb python mg_l11_family.py   (needs the val run's n*)
             -> OUT/l1/fam_NAME_ev.npy + OUT/fam_NAME_Rev.npy     (box/gate.py keep --ev / --ev-rows)
L11 knobs: L1DIR (dir of mg_l11_{mode}_c{d}.npz); NOL1=1 reference arm without the L1 block; L1DROP=<regex> drop L1
       columns; OUT (outputs, default DIR; the box's lineage dir is only read); SMOKE=1 accept partial L1 files (train
       only on rows that have them; NMAX 20, one seed; not gateable); JOINCHECK=1 join + asserts, then exit.
Knobs of box/family.py: ROWSEL=delay48|evalw; DROP=<regex> drop base columns; NOEXPO=1; NOQ23=1; NOINIT=1 no backbone
       init_score; SEEDS=1,2; NMAX=600; N_THREADS.
Exposure features: read from DIR/expo_{mode}.npz if the box already built it there (they depend only on the cache rows),
else built once into OUT/expo_{mode}.npz.
Join: training block d of the cache (rows from cutoff c_d, recovered as family.py does) takes the L1 columns of the
cutoff-d fit, matched on the train-row index (a row that appears in two blocks gets each block's own fit); test rows
take the day-4 (val) / day-7 (final, eval.npz row index) fit. Every row must be found (asserted, except SMOKE).
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re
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
DIR, NAME = os.environ["DIR"], os.environ["NAME"]
DROP = os.environ.get("DROP", ""); NOEXPO = int(os.environ.get("NOEXPO", 0)); NOQ23 = int(os.environ.get("NOQ23", 0))
NOINIT = int(os.environ.get("NOINIT", 0))
DAY, T0 = 86400, 1737331200; F32 = np.float32; K = 24
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03),
            dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02)]
SMOKE = int(os.environ.get("SMOKE", 0)); NOL1 = int(os.environ.get("NOL1", 0)); L1DROP = os.environ.get("L1DROP", "")
L1DIR = os.environ.get("L1DIR", "data_l11"); OUT = os.environ.get("OUT", DIR); os.makedirs(OUT, exist_ok=True)
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "1" if SMOKE else "1,2").split(","))
NSJ = f"{OUT}/fam_{NAME}_nstar.json"
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
r_ts = T["e_ts"][T["r_ev"]]
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
if MODE == "val":
    PRE = os.environ.get("PRE", "v_")
    Xtr = np.load(f"{DIR}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{DIR}/{PRE}ytr.npy"); Rtr = np.load(f"{DIR}/{PRE}Rtr.npy")
    Xte = np.load(f"{DIR}/{PRE}Xva.npy"); Rte = np.load(f"{DIR}/{PRE}Rva.npy"); yte = np.load(f"{DIR}/{PRE}yva.npy")
    cols = open(f"{DIR}/{PRE}cols.txt").read().split(); c_te = T0 + 4 * DAY
    te_u, te_i, te_ts = T["r_user"][Rte], T["r_item"][Rte], r_ts[Rte]
else:
    Xtr = np.load(f"{DIR}/final_Xtr.npy", mmap_mode="r"); ytr = np.load(f"{DIR}/final_ytr.npy"); Rtr = np.load(f"{DIR}/final_Rtr.npy")
    Xte = np.load(f"{DIR}/final_Xev.npy"); Rte = np.load(f"{DIR}/final_Rev.npy"); yte = None
    cols = open(f"{DIR}/final_cols.txt").read().split(); c_te = T0 + 7 * DAY
    te_u, te_i, te_ts = E["r_user"][Rte], E["r_item"][Rte], E["e_ts"][E["r_ev"][Rte]]
cb = cols.index("postU_pclick")
keep = np.array([j for j, c in enumerate(cols) if not (DROP and re.search(DROP, c))])
say(f"{MODE} {NAME}: dropped {len(cols) - len(keep)} of {len(cols)} base columns"
    + (f": {[c for c in cols if re.search(DROP, c)]}" if DROP else "") + f"; noexpo {NOEXPO} noq23 {NOQ23} noinit {NOINIT}")
ets = r_ts[Rtr]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
assert ((ets >= T0 + blk * DAY)).all(), "a training row lies before its block's cutoff"
say(f"train rows {len(Rtr):,}, blocks {[(int(d), int((blk == d).sum())) for d in np.unique(blk)]}")


# ---------------------------------------------------------------- L11: L1 columns joined by row index
def load_l1():
    ndays = 3 if MODE == "val" else 6
    assert np.unique(blk).tolist() == list(range(1, ndays + 1)), f"cache blocks {np.unique(blk).tolist()}"
    if NOL1:
        return np.zeros((len(Rtr), 0), F32), np.zeros((len(Rte), 0), F32), []
    names_ = None

    def one(day, keys, at):
        nonlocal names_
        z = np.load(f"{L1DIR}/mg_l11_{MODE}_c{day}.npz")
        assert int(z["cut"]) == T0 + day * DAY and str(z["mode"]) == MODE
        nm = [str(x) for x in z["names"]]
        if names_ is None:
            names_ = nm
        assert nm == names_, f"column names differ in day {day}"
        rows_, X_ = z["rows"].astype(np.int64), z["X"]
        o = np.argsort(rows_); p = np.minimum(np.searchsorted(rows_[o], keys), len(rows_) - 1)
        ok = rows_[o][p] == keys
        say(f"  L1 day {day}: {ok.sum():,}/{len(keys):,} rows joined ({z['cfg']})")
        if not SMOKE:
            assert ok.all() and len(rows_) == len(keys), f"L1 join incomplete for day {day}"
        return X_[o[p[ok]]], at[ok]

    Ltr_, Lte_ = None, None
    for d in range(1, ndays + 1):
        m = np.flatnonzero(blk == d)
        Xd, at = one(d, Rtr[m].astype(np.int64), m)
        if Ltr_ is None:
            Ltr_ = np.full((len(Rtr), Xd.shape[1]), np.nan, F32)
        Ltr_[at] = Xd
    Xd, at = one(ndays + 1, Rte.astype(np.int64), np.arange(len(Rte)))
    Lte_ = np.full((len(Rte), Xd.shape[1]), np.nan, F32); Lte_[at] = Xd
    kl = [j for j, n in enumerate(names_) if not (L1DROP and re.search(L1DROP, n))]
    Ltr_, Lte_, names_ = Ltr_[:, kl], Lte_[:, kl], [names_[j] for j in kl]
    if not SMOKE:   # the L1 columns are finite by construction; a NaN block would mean a broken join
        for nm_, A in (("train", Ltr_), ("test", Lte_)):
            fr = float(np.isnan(A).any(1).mean()); say(f"  L1 {nm_}: rows with a NaN {fr:.2e}")
            assert fr < 1e-3, f"L1 {nm_} block has NaN rows ({fr:.3%})"
    return Ltr_, Lte_, names_


Ltr, Lte, l1names = load_l1()
say(f"L1 block: {len(l1names)} columns {l1names[:6]}..., NOL1 {NOL1}")
if int(os.environ.get("JOINCHECK", 0)):
    print("JOINCHECK_OK", flush=True)
    raise SystemExit(0)


def core(c, tgt_u, tgt_i, first_mask, pw=0.5):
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


_hu = np.r_[T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))],
            E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]].astype(np.int64)
_hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); _hts = np.r_[T["h_ts"], E["h_ts"]]
GC = ["g_lpi", "g_lpi_rel", "g_lpi_dmax", "g_exgrp", "g_exgrp_dmax", "g_exwin", "g_exwin_dmax", "g_exgrp_c",
      "g_exgrp_c_dmax", "g_exwin_c", "g_exwin_c_dmax", "g_nsame", "g_cosg"]


def q23(c, u, it, fm, KG=20):
    from scipy.special import digamma
    from sklearn.cluster import KMeans
    Fi, e_ev, _ = core(c, u, it, fm)
    m = r_ts < c; bu = T["r_user"][m].astype(np.int64); bi = T["r_item"][m].astype(np.int64)
    it = it.astype(np.int64); ni = np.bincount(np.r_[bi, it[fm]], minlength=NI)
    unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
    G = unit(Fi[:, 1:])
    km = KMeans(KG, n_init=3, random_state=0).fit(G[np.argsort(-ni)[:8000], :19]); Cn = unit(km.cluster_centers_)
    lab = (G[:, :19] @ Cn.T).argmax(1)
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


XC = f"{DIR}/expo_{MODE}.npz"          # the box's own exposure cache for this lineage, if built (read only; only in a
if not (os.path.exists(XC) and os.path.exists(f"{DIR}/VAL_CACHE_DONE")):   # fam2.sh lineage dir, where family.py built it)
    XC = f"{OUT}/expo_{MODE}.npz"
if os.path.exists(XC):
    z = np.load(XC); Ate, Ftr, names = z["Ate"], z["Ftr"], list(z["names"]); assert len(Ftr) == len(Rtr) and len(Ate) == len(Rte)
    say(f"exposure features from {XC}")
else:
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
    names = names + GC
    np.savez(XC + ".tmp.npz", Ate=Ate, Ftr=Ftr, names=np.array(names)); os.replace(XC + ".tmp.npz", XC)
if int(os.environ.get("EXPO_ONLY", 0)):
    raise SystemExit(0)
nf = 0 if NOEXPO else (len(names) - len(GC) if NOQ23 else len(names))
init_tr = np.zeros(len(Rtr))
if not NOINIT:
    for s in range(0, len(Rtr), 500000):
        init_tr[s:s + 500000] = logit(np.asarray(Xtr[s:s + 500000, cb], dtype=np.float64))
init_te = np.zeros(len(Xte)) if NOINIT else logit(Xte[:, cb].astype(np.float64))


# idea C row populations: ROWSEL=delay48 keeps training targets >= 48 h after their cutoff; ROWSEL=evalw reweights
# rows so the target-delay distribution (0-24 / 24-48 / 48-72 / 72+ h) matches the eval set's (cutoff day 7).
ROWSEL = os.environ.get("ROWSEL", "")
dly = (ets - (T0 + blk * DAY)) / 3600.0
rows = np.arange(len(Rtr)); wts = None
if ROWSEL == "delay48":
    rows = np.flatnonzero(dly >= 48)
elif ROWSEL == "evalw":
    bins = [0, 24, 48, 72, 1e9]
    ev_d = (E["e_ts"] - (T0 + 7 * DAY)) / 3600.0
    pe_ = np.histogram(ev_d, bins)[0] / len(ev_d); pt_ = np.histogram(dly, bins)[0] / len(dly)
    wb = np.where(pt_ > 0, pe_ / np.maximum(pt_, 1e-12), 0); wts = wb[np.digitize(dly, bins[1:-1])].astype(F32)
    say(f"  evalw: eval delay shares {np.round(pe_, 3)}, train {np.round(pt_, 3)}, weights {np.round(wb, 2)}")
elif ROWSEL:
    raise SystemExit(f"unknown ROWSEL {ROWSEL}")
if ROWSEL:
    say(f"  {ROWSEL}: {len(rows):,} of {len(Rtr):,} training rows")
if SMOKE and len(l1names):   # partial L1 files: train only on rows that have L1 columns
    rows = rows[~np.isnan(Ltr[rows]).any(1)]
    if wts is not None:
        wts = wts[rows]
    say(f"  SMOKE: {len(rows):,} training rows with L1 columns")


class Seq(lgb.Sequence):   # base columns (kept) | L1 block | exposure columns
    def __init__(self, X, F, nf):
        self.X, self.F, self.nf, self.batch_size = X, F, nf, 200000

    def __len__(self):
        return len(rows)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            r = rows[idx]
            return np.r_[np.asarray(self.X[r])[keep], Ltr[r], self.F[r, :self.nf]].astype(np.float64)
        r = rows[idx]
        if r[-1] - r[0] + 1 == len(r):                               # contiguous: a cheap memmap slice
            xa = np.asarray(self.X[r[0]:r[-1] + 1], dtype=F32)
        else:
            xa = np.asarray(self.X[r], dtype=F32)
        return np.hstack([xa[:, keep], Ltr[r], self.F[r][:, :self.nf]])


FNAMES = [cols[j] for j in keep] + l1names + list(names[:nf])
NMAX, STEP, GROW = int(os.environ.get("NMAX", 20 if SMOKE else 600)), 10, 1.42
GRID = np.arange(STEP, NMAX + 1, STEP)
nst = json.load(open(NSJ)) if MODE == "final" else {}
dtr = lgb.Dataset(Seq(Xtr, Ftr, nf), ytr[rows], weight=wts, init_score=None if NOINIT else init_tr[rows], free_raw_data=True,
                  params={"num_threads": NT, "verbose": -1})
dtr.construct()
XT = np.hstack([Xte[:, keep], Lte, Ate[:, :nf]])
assert XT.shape[1] == len(FNAMES)
del Lte
Z = {}


def gain_report(mdl):   # L11 sanity: where the L1 columns rank by gain (rank > 60 for all = wrong join or redundant)
    g = mdl.feature_importance("gain"); assert len(g) == len(FNAMES)
    o = np.argsort(-g); rank = np.empty(len(g), int); rank[o] = np.arange(1, len(g) + 1); tot = g.sum() + 1e-12
    say("  top 30 by gain: " + ", ".join(f"{FNAMES[j]} {g[j] / tot:.3f}" for j in o[:30]))
    if l1names:
        jl = [FNAMES.index(n) for n in l1names]
        say("  L1 columns by gain rank: " + ", ".join(f"{FNAMES[j]}#{rank[j]}" for j in sorted(jl, key=lambda j: rank[j])))
        best = min(rank[j] for j in jl); share = sum(g[j] for j in jl) / tot
        say(f"  SANITY L1 best gain rank {best} of {len(g)}, L1 gain share {share:.3f} -> "
            + ("OK" if best <= 30 else "WEAK (>30)" if best <= 60 else "STOP-CHECK (>60: join wrong or redundant)"))

for ci, cf in enumerate(BAG_CFGS):
    for seed in SEEDS:
        prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                   num_threads=NT, seed=seed, **cf)
        if MODE == "val":
            mdl = lgb.train(prm, dtr, NMAX)
            zz = np.zeros((len(GRID), len(XT)), F32); acc = init_te.copy()
            for g, n in enumerate(GRID):
                acc += mdl.predict(XT, raw_score=True, start_iteration=n - STEP, num_iteration=STEP); zz[g] = acc
            Z[ci, seed] = zz
            if ci == 0 and seed == SEEDS[0]:
                gain_report(mdl)
            say(f"  cfg {ci} seed {seed}: AUC at 100/200/300/600 rounds "
                + " ".join(f"{roc_auc_score(yte, zz[GRID.tolist().index(n)]):.5f}" for n in (100, 200, 300, 600) if n <= NMAX))
        else:
            n = int(round(nst[str(ci)] * GROW))
            mdl = lgb.train(prm, dtr, n)
            Z[ci, seed] = mdl.predict(XT, raw_score=True) + init_te
            say(f"  cfg {ci} seed {seed}: final {n} rounds (n* {nst[str(ci)]} x {GROW})")
del dtr
if MODE == "final":
    p = sum(rankdata(Z[k]) for k in Z); p = p / p.max()
    assert len(p) == 529390 and np.isfinite(p).all()
    os.makedirs(f"{OUT}/l1", exist_ok=True); np.save(f"{OUT}/l1/fam_{NAME}_ev.npy", p); np.save(f"{OUT}/fam_{NAME}_Rev.npy", Rte)
    say(f"wrote {OUT}/l1/fam_{NAME}_ev.npy ({len(p):,} rows) + {OUT}/fam_{NAME}_Rev.npy (eval.npz row indices)")
    open(f"{OUT}/fam_{NAME}_FINAL_DONE", "w").close()
else:
    ns = {ci: int(GRID[np.argmax([np.mean([roc_auc_score(yte, Z[ci, s][g]) for s in SEEDS]) for g in range(len(GRID))])])
          for ci in range(len(BAG_CFGS))}
    p = sum(rankdata(Z[ci, s][ns[ci] // STEP - 1]) for ci in ns for s in SEEDS); p = p / p.max()
    np.save(f"{OUT}/fam_{NAME}_pva_bag.npy", p); np.save(f"{OUT}/fam_{NAME}_Rva.npy", Rte)
    json.dump({str(c): v for c, v in ns.items()}, open(NSJ, "w"))
    say(f"VAL {NAME}: n* {ns}, bag AUC {roc_auc_score(yte, p):.5f}" + (" (SMOKE: not gateable)" if SMOKE else ""))
    open(f"{OUT}/fam_{NAME}_VAL_DONE", "w").close()
