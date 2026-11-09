#!/usr/bin/env python3
"""box6 S4 (marla 17:32): teacher OOF fold trainer. Trains box6_j26k20a's shipped recipe (features-only 11-way
MNL slate net, 8 epochs, last epoch, LOSS=mnl) on one event-fold of a leg's training frames and scores the other
fold; writes the held-out probabilities for the student's soft labels (in {PRE}Rtr order once combined).

usage: LEG=va|d6|ev FOLD=0|1 SEED=0|1 NT=8 OUTDIR=box/work/s4 python box/box6_s4_teacher_oof.py
Paths (leg): va  DATA=box/work/k20 PRE=v_     EXPO_TR=box/work/box6_j26k20/mx_a_tr.npy  EXPO_TE=.../mx_a_va.npy
             d6  DATA=box/work/i2c_k20_d6 PRE=d6_ EXPO_TR=box/work/osp_r10/mx_a_k20d6_tr.npy EXPO_TE=.../mx_a_k20d6_va.npy
             ev  DATA=box/work/k20 PRE=final_ EXPO_TR=box/work/box6_j26k20/mx_a_ftr.npy EXPO_TE=.../mx_a_fev.npy
"""
import os, sys, json, time
import numpy as np

LEG = os.environ["LEG"]; FOLD = int(os.environ.get("FOLD", "0")); SEED = int(os.environ.get("SEED", "0"))
OUTDIR = os.environ.get("OUTDIR", "box/work/s4"); os.makedirs(OUTDIR, exist_ok=True)
P = {
    "va": dict(DATA="box/work/k20", PRE="v_", TR="box/work/box6_j26k20/mx_a_tr.npy", TE="box/work/box6_j26k20/mx_a_va.npy"),
    "d6": dict(DATA="box/work/i2c_k20_d6", PRE="d6_", TR="box/work/osp_r10/mx_a_k20d6_tr.npy", TE="box/work/osp_r10/mx_a_k20d6_va.npy"),
    "ev": dict(DATA="box/work/k20", PRE="final_", TR="box/work/box6_j26k20/mx_a_ftr.npy", TE="box/work/box6_j26k20/mx_a_fev.npy"),
}[LEG]
os.environ["DATA_DIR"] = P["DATA"]; os.environ["CACHE_PRE"] = P["PRE"]; os.environ["LOSS"] = "mnl"
os.environ["SEED"] = str(SEED); os.environ["N_THREADS"] = os.environ.get("NT", "8")
sys.argv = ["r5b_slatenet_expo.py", "val"]
sys.path.insert(0, ".")
import importlib.util
spec = importlib.util.spec_from_file_location("s4sn", "r5b_slatenet_expo.py")
sn = importlib.util.module_from_spec(spec); spec.loader.exec_module(sn)
T = sn.T; Edict = sn.E
t0 = time.time(); say = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)

DATA, PRE = P["DATA"], P["PRE"]
Xtr = np.load(f"{DATA}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{DATA}/{PRE}ytr.npy"); Rtr = np.load(f"{DATA}/{PRE}Rtr.npy")
Etr = np.load(P["TR"], mmap_mode="r")
assert len(Etr) == len(Xtr) and len(ytr) == len(Rtr), (len(Etr), len(Xtr), len(ytr), len(Rtr))
ev = T["r_ev"][Rtr].reshape(-1, 10); assert (ev == ev[:, :1]).all(), "train rows not grouped by event"
E = len(ev); rng = np.random.default_rng(0); fA = rng.random(E) < 0.5
rowsA = np.flatnonzero(np.repeat(fA, 10)); rowsB = np.flatnonzero(~np.repeat(fA, 10))
assert FOLD in (0, 1)
tr_rows, te_rows = (rowsA, rowsB) if FOLD == 0 else (rowsB, rowsA)
say(f"{LEG} fold {FOLD} seed {SEED}: events {E}, train rows {len(tr_rows):,}, score rows {len(te_rows):,}")
Xa, stats = sn.prep(Xtr[tr_rows]); Xb, _ = sn.prep(Xtr[te_rows], stats)
Ea, es = sn.prep(Etr[tr_rows]); Eb, _ = sn.prep(Etr[te_rows], es)
tra = sn.event_tensors(T, Rtr[tr_rows], Xa, Ea); teb = sn.event_tensors(T, Rtr[te_rows], Xb, Eb)
model, _ = sn.train(tra, ytr[tr_rows], epochs=int(os.environ.get("EPOCHS", "8")))
p = sn.predict(model, teb).astype(np.float32)
from sklearn.metrics import roc_auc_score as AUC
say(f"{LEG} fold {FOLD} seed {SEED}: held-out AUC {AUC(ytr[te_rows].astype(int), p):.5f}; p mean {p.mean():.4f}")
np.save(f"{OUTDIR}/{LEG}_fold{FOLD}_seed{SEED}_rows.npy", te_rows.astype(np.int64))
np.save(f"{OUTDIR}/{LEG}_fold{FOLD}_seed{SEED}_p.npy", p)
say("TEACHER_FOLD_DONE")
