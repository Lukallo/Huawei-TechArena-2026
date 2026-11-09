#!/usr/bin/env python3
"""J19 (box5): box/family.py with a LEARNER knob; everything above the training loop is family.py verbatim.
  LEARNER=lgb (control, = family.py) | lin (LightGBM linear_tree=True, LINLAM=linear_lambda) | cat (CatBoost Logloss,
  backbone logit as baseline, depth 6 and 8 as the two bag configs, lr 0.05, border_count 254, NMAX_CAT=2000 its,
  n* chosen on a 50-iteration grid as family.py does on its 10-round grid; final its = n* x 1.42).

Box family trainer:Adarsh's r6_q28_family.py recipe (exposure Q11 + Q23 columns, backbone init, bag members at
fold-chosen n*, final rounds n* x 1.42), generalised to any lineage dir built by box/drivers/fam.sh, plus ablation
knobs for idea B. Feature-building code is r6_q28_family.py's, unchanged (imported pieces copied verbatim below).

  MODE=val   DIR=box/work/k24 NAME=k24g python box/family.py   # -> DIR/fam_NAME_pva_bag.npy, DIR/fam_NAME_Rva.npy
  MODE=final DIR=box/work/k24 NAME=k24g python box/family.py   # -> DIR/l1/fam_NAME_ev.npy (rows DIR/final_Rev.npy)
Knobs: ROWSEL=delay48|evalw (idea C row populations); DROP=<regex>  drop base columns whose name matches (re.search); NOEXPO=1 no exposure/Q23 columns;
       NOQ23=1 only the Q11 exposure columns; NOINIT=1 no backbone init_score; SEEDS=1,2; NMAX=600; N_THREADS.
Exposure features are cached per DIR and mode in DIR/expo_{mode}.npz (they don't depend on the knobs).
"""
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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
SEEDS = tuple(int(x) for x in os.environ.get("SEEDS", "1,2").split(","))
NSJ = f"{DIR}/fam_{NAME}_nstar.json"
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


XC = f"{DIR}/expo_{MODE}.npz"
if os.path.exists(XC):
    z = np.load(XC); Ate, Ftr, names = z["Ate"], z["Ftr"], list(z["names"]); assert len(Ftr) == len(Rtr)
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
# global training slots (box-wide LightGBM concurrency): BOX_SLOTS lock files in box/work/.slots, held until exit
import fcntl
_SL = int(os.environ.get("BOX_SLOTS", 4)); os.makedirs("box/work/.slots", exist_ok=True); _held = None
while _held is None:
    for _i in range(_SL):
        _fh = open(f"box/work/.slots/{_i}", "w")
        try:
            fcntl.flock(_fh, fcntl.LOCK_EX | fcntl.LOCK_NB); _held = _fh; break
        except OSError:
            _fh.close()
    if _held is None:
        time.sleep(20)
say(f"training slot acquired ({_SL} box-wide)")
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


class Seq(lgb.Sequence):
    def __init__(self, X, F, nf):
        self.X, self.F, self.nf, self.batch_size = X, F, nf, 200000

    def __len__(self):
        return len(rows)

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            r = rows[idx]
            return np.r_[np.asarray(self.X[r])[keep], self.F[r, :self.nf]].astype(np.float64)
        r = rows[idx]
        if r[-1] - r[0] + 1 == len(r):                               # contiguous: a cheap memmap slice
            xa = np.asarray(self.X[r[0]:r[-1] + 1], dtype=F32)
        else:
            xa = np.asarray(self.X[r], dtype=F32)
        return np.hstack([xa[:, keep], self.F[r][:, :self.nf]])


LEARNER = os.environ.get("LEARNER", "lgb"); LINLAM = float(os.environ.get("LINLAM", 1.0))
assert LEARNER in ("lgb", "lin", "cat"), LEARNER
say(f"LEARNER {LEARNER}" + (f" linear_lambda {LINLAM}" if LEARNER == "lin" else ""))
NMAX, STEP, GROW = int(os.environ.get("NMAX", 600)), 10, 1.42
if LEARNER == "cat":
    NMAX, STEP = int(os.environ.get("NMAX_CAT", 2000)), 50
    BAG_CFGS = [dict(depth=6), dict(depth=8)]
GRID = np.arange(STEP, NMAX + 1, STEP)
nst = json.load(open(NSJ)) if MODE == "final" else {}
XT = np.hstack([Xte[:, keep], Ate[:, :nf]])
if LEARNER == "cat":
    from catboost import CatBoost, Pool
    sq = Seq(Xtr, Ftr, nf); Xall = np.vstack([sq[np.arange(s, min(s + 500000, len(rows)))] for s in range(0, len(rows), 500000)])
    say(f"  catboost train matrix {Xall.shape} ({Xall.nbytes / 1e9:.1f} GB)")
    dtr = Pool(Xall, ytr[rows], weight=wts, baseline=None if NOINIT else init_tr[rows]); del Xall
else:
    dprm = {"num_threads": NT, "verbose": -1}
    if LEARNER == "lin":
        dprm["linear_tree"] = True
    dtr = lgb.Dataset(Seq(Xtr, Ftr, nf), ytr[rows], weight=wts, init_score=None if NOINIT else init_tr[rows],
                      free_raw_data=LEARNER != "lin", params=dprm)
    dtr.construct()
Z = {}
for ci, cf in enumerate(BAG_CFGS):
    for seed in SEEDS:
        if LEARNER == "cat":
            cprm = dict(loss_function="Logloss", learning_rate=0.05, border_count=254, thread_count=NT, random_seed=seed,
                        verbose=0, allow_writing_files=False, **cf)
            if MODE == "val":
                mdl = CatBoost(dict(cprm, iterations=NMAX)).fit(dtr)
                zz = np.zeros((len(GRID), len(XT)), F32)
                for g, raw in enumerate(mdl.staged_predict(XT, prediction_type="RawFormulaVal", eval_period=STEP)):
                    if g < len(GRID):
                        zz[g] = raw + init_te
                Z[ci, seed] = zz
                say(f"  cfg {ci} seed {seed}: AUC at 500/1000/1500/2000 its "
                    + " ".join(f"{roc_auc_score(yte, zz[GRID.tolist().index(n)]):.5f}" for n in (500, 1000, 1500, 2000) if n <= NMAX))
            else:
                n = int(round(nst[str(ci)] * GROW))
                mdl = CatBoost(dict(cprm, iterations=n)).fit(dtr)
                Z[ci, seed] = mdl.predict(XT, prediction_type="RawFormulaVal") + init_te
                say(f"  cfg {ci} seed {seed}: final {n} its (n* {nst[str(ci)]} x {GROW})")
            continue
        prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                   num_threads=NT, seed=seed, **cf)
        if LEARNER == "lin":
            prm.update(linear_tree=True, linear_lambda=LINLAM)
        if MODE == "val":
            mdl = lgb.train(prm, dtr, NMAX)
            zz = np.zeros((len(GRID), len(XT)), F32); acc = init_te.copy()
            for g, n in enumerate(GRID):
                acc += mdl.predict(XT, raw_score=True, start_iteration=n - STEP, num_iteration=STEP); zz[g] = acc
            Z[ci, seed] = zz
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
    os.makedirs(f"{DIR}/l1", exist_ok=True); np.save(f"{DIR}/l1/fam_{NAME}_ev.npy", p)
    say(f"wrote {DIR}/l1/fam_{NAME}_ev.npy ({len(p):,} rows, {DIR}/final_Rev.npy order)")
    open(f"{DIR}/fam_{NAME}_FINAL_DONE", "w").close()
else:
    ns = {ci: int(GRID[np.argmax([np.mean([roc_auc_score(yte, Z[ci, s][g]) for s in SEEDS]) for g in range(len(GRID))])])
          for ci in range(len(BAG_CFGS))}
    p = sum(rankdata(Z[ci, s][ns[ci] // STEP - 1]) for ci in ns for s in SEEDS); p = p / p.max()
    np.save(f"{DIR}/fam_{NAME}_pva_bag.npy", p); np.save(f"{DIR}/fam_{NAME}_Rva.npy", Rte)
    json.dump({str(c): v for c, v in ns.items()}, open(NSJ, "w"))
    say(f"VAL {NAME}: n* {ns}, bag AUC {roc_auc_score(yte, p):.5f}")
    open(f"{DIR}/fam_{NAME}_VAL_DONE", "w").close()
