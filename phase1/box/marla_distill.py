#!/usr/bin/env python3
"""marla S4 (pre-registered box/MESSAGES.md 17:3x UTC 4 Nov): privileged-feature DISTILLATION student. A slate-FREE LightGBM trained with
soft labels y' = (1 - tau) * y + tau * P_teacher on a lineage cache; the teacher (a P5 slate net) is seen ONLY through its out-of-fold
probabilities on the training rows; at score time the student sees only its own (slate-free) columns.
  MODE=val  DIR=<cache dir> PRE=v_ TEACHER=<P_teacher on {PRE}Rtr rows, same order> DROP=<regex of slate-context column names>
            TAUS=0,0.3,0.5 SEEDS=1,2 NT=24 NAME=marla_s4 python box/marla_distill.py
            -> DIR/{NAME}_tau{t}_va.npy (rank-avg over the 2 house bag configs x seeds, {PRE}Rva order) + DIR/{NAME}_Rva.npy + {NAME}_nstar.json
  MODE=apply DIR=<cache dir> PRE=d6_|final_ TEACHER=<OOF at that origin> DROP=... NSTAR_FROM=<the val json> ... -> DIR/{NAME}_tau{t}_{TAG}.npy
Student params = the house fam2 bag (box/family.py BAG_CFGS), objective cross_entropy (soft labels), bagging .8, l2 10. Rounds n* per
config = inner 2-fold by EVENT on the TRAINING frames of the tau = 0 control (early stopping on the held-out training fold; NO val / test
labels), the same n* for every tau (declared). DROP removes every column whose name matches (the slate-context rule); the kept list is written
to DIR/{NAME}_cols.txt and must be identical across legs (asserted in apply mode)."""
import json, os, re, time
import lightgbm as lgb, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "val"); DIR = os.environ["DIR"]; PRE = os.environ.get("PRE", "v_"); NAME = os.environ.get("NAME", "marla_s4"); TAG = os.environ.get("TAG", "d6")
NT = int(os.environ.get("NT", 16)); SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2").split(",")]; TAUS = [float(t) for t in os.environ.get("TAUS", "0,0.3,0.5").split(",")]
DROP = os.environ.get("DROP", ""); NMAX = int(os.environ.get("NMAX", 1500)); PATIENCE = 60
BAG_CFGS = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03), dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02)]
F32 = np.float32

cols = open(f"{DIR}/{PRE}cols.txt").read().split("\n"); cols = [c for c in cols if c]
keep = np.array([not (DROP and re.search(DROP, c)) for c in cols]); kept = [c for c, k in zip(cols, keep) if k]
say(f"{MODE} {NAME}: {len(cols)} cache columns, DROP '{DROP}' removes {int((~keep).sum())} -> {len(kept)} student columns")
Xtr = np.load(f"{DIR}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{DIR}/{PRE}ytr.npy").astype(np.float64); Rtr = np.load(f"{DIR}/{PRE}Rtr.npy")
T = np.load(os.environ["TEACHER"]).astype(np.float64).ravel(); assert len(T) == len(ytr) == len(Rtr), (len(T), len(ytr)); assert np.isfinite(T).all() and T.min() >= 0 and T.max() <= 1, "teacher must be a probability per training row"
say(f"train rows {len(ytr):,} (events {len(ytr) // 10:,}); teacher OOF AUC on the training rows {AUC(ytr.astype(int), T):.5f} (information), mean {T.mean():.4f} vs y {ytr.mean():.4f}")
Xk = np.asarray(Xtr, F32)[:, keep]; del Xtr
if MODE == "val":
    Xte = np.load(f"{DIR}/{PRE}Xva.npy")[:, keep].astype(F32); yte = np.load(f"{DIR}/{PRE}yva.npy").astype(int); Rte = np.load(f"{DIR}/{PRE}Rva.npy")
    open(f"{DIR}/{NAME}_cols.txt", "w").write("\n".join(kept))
else:
    Xte = np.load(f"{DIR}/{PRE}Xev.npy" if PRE == "final_" else f"{DIR}/{PRE}Xva.npy")[:, keep].astype(F32); Rte = np.load(f"{DIR}/{PRE}Rev.npy" if PRE == "final_" else f"{DIR}/{PRE}Rva.npy"); yte = None
    assert open(f"{DIR}/{NAME}_cols.txt").read().split("\n") == kept, "student column list differs from the val run's"
    assert np.load(f"{DIR}/{PRE}Rtr.npy").shape == Rtr.shape
prm0 = dict(objective="cross_entropy", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT)

# n* per bag config: inner 2-fold by event on the tau = 0 control (training frames only)
NSJ = f"{DIR}/{NAME}_nstar.json"
if os.environ.get("NSTAR_FROM"):
    ns = {int(k): int(v) for k, v in json.load(open(os.environ["NSTAR_FROM"])).items()}; say(f"n* fixed from {os.environ['NSTAR_FROM']}: {ns}")
else:
    assert MODE == "val"; E = len(ytr) // 10; f = np.repeat(np.random.default_rng(0).random(E) < 0.5, 10); ns = {}
    for ci, cf in enumerate(BAG_CFGS):
        bi = []
        for trm in (f, ~f):
            d1 = lgb.Dataset(Xk[trm], ytr[trm], params={"feature_pre_filter": False}); d2 = lgb.Dataset(Xk[~trm], ytr[~trm], reference=d1)
            b = lgb.train(dict(prm0, seed=SEEDS[0], **cf), d1, NMAX, valid_sets=[d2], callbacks=[lgb.early_stopping(PATIENCE, verbose=False)]); bi.append(max(b.best_iteration, 50))
        ns[ci] = int(np.mean(bi)); say(f"cfg {ci} {cf}: inner-fold best iterations {bi} -> n* {ns[ci]}")
    json.dump({str(c): v for c, v in ns.items()}, open(NSJ, "w"))
out = {}
for tau in TAUS:
    yy = (1 - tau) * ytr + tau * T; Z = []
    for ci, cf in enumerate(BAG_CFGS):
        d = lgb.Dataset(Xk, yy, params={"feature_pre_filter": False})
        for s in SEEDS:
            m = lgb.train(dict(prm0, seed=s, bagging_seed=s, feature_fraction_seed=s, **cf), d, ns[ci]); Z.append(m.predict(Xte, raw_score=True))
            if MODE == "val": say(f"  tau {tau} cfg {ci} seed {s}: {ns[ci]} rounds, val AUC {AUC(yte, Z[-1]):.5f}")
    p = np.mean([rankdata(z) / len(z) for z in Z], 0).astype(F32); suf = "va" if MODE == "val" else TAG
    np.save(f"{DIR}/{NAME}_tau{tau:g}_{suf}.npy", p); out[tau] = p
    say(f"TAU {tau:g}: bag {'val AUC ' + format(AUC(yte, p), '.5f') if yte is not None else 'written'} -> {DIR}/{NAME}_tau{tau:g}_{suf}.npy")
np.save(f"{DIR}/{NAME}_R{'va' if MODE == 'val' else TAG}.npy", Rte)
if len(out) > 1 and yte is not None:
    from scipy.stats import spearmanr
    base = out[min(out)]; say("spearman vs tau 0: " + ", ".join(f"tau {t:g} {spearmanr(base, out[t])[0]:.4f}" for t in out if t != min(out)))
say("DONE")
