#!/usr/bin/env python3
"""box1 R158: the old-taste signal as FEATURES inside the K24 GBDT member (instead of residual init; Marsellus 03:55 R157-members lane).
K24 val cache (box/work/k24 v_Xtr / v_Xva, 141 cols, frames = train_events(C_d, C4) for d = 1, 2, 3, TARGETS=all, STEP 24 h, features as of
C_d). New columns per row, computed as of the row's frame cut on the CLEAN pool (unique (u,i,ts) over history entries < cut of events < cut
or of the frame's own events, + slate clicks < cut), R25 vectors at that cut:
  t_r25 = cos(Rocchio U, v);  t_anti = cos(anti-decay(10 d) Rocchio U, v);  t_dlt = t_anti - t_r25
Model = pipeline.py's bag config 0 (num_leaves 31, min_data 1000, ff 0.4, lr 0.03, 1500 rounds) with the BACKBONE init (logit postU_pclick),
base (141 cols) vs +3 cols, same seed.   FEAT=1 SEED=1 python box/box1_r158_k24feat.py   -> box/work/r158/k24_f{FEAT}_s{SEED}_va.npy
"""
import os, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score as A
NI = 50000; T0, DAY = 1737331200, 86400; C4 = T0 + 4 * DAY; D = "box/work/k24"; OUT = "box/work/r158"; os.makedirs(OUT, exist_ok=True)
FEAT = int(os.environ.get("FEAT", 1)); SEED = int(os.environ.get("SEED", 1)); NT = int(os.environ.get("NT", 22))
T = np.load("data/train.npz"); r_ev, r_u, r_i, r_c, ets, eu = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"], T["e_ts"], T["e_user"].astype(np.int64); rt = ets[r_ev]
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
NU = int(max(eu.max(), r_u.max())) + 1; hl = np.diff(T["h_off"]); hev = np.repeat(np.arange(len(hl)), hl)
def first_events(c, end):
    m = np.where((ets >= c) & (ets < end))[0]; _, f = np.unique(eu[m], return_index=True); return m[f]
def train_events(c, end):
    return np.union1d(first_events(c, end), np.where((ets >= c) & (ets < min(c + DAY, end)))[0])
def rows_of(evs):
    sel = np.zeros(len(ets), bool); sel[evs] = True; rows = np.where(sel[r_ev])[0]; return rows[np.argsort(r_ev[rows], kind="stable")]
def feats(cut, rows):
    evs = np.unique(r_ev[rows]); sc = np.zeros(len(ets), bool); sc[evs] = True
    kp = ((ets[hev] < cut) | sc[hev]) & (T["h_ts"] < cut); cl = (rt < cut) & (r_c == 1)
    key = np.unique(np.stack([np.r_[eu[hev][kp], r_u[cl]], np.r_[T["h_item"][kp].astype(np.int64), r_i[cl]], np.r_[T["h_ts"][kp], rt[cl]].astype(np.int64)], 1), axis=0)
    cu, ci, ct = key[:, 0], key[:, 1], key[:, 2]
    V = unit(np.load(f"box/work/r25/sphfit_c{cut}_k24_r25gb1.npy").astype(np.float64))
    def roc(w):
        S = np.zeros((NU, 8)); np.add.at(S, cu, V[ci] * w[:, None]); return unit(S)
    u, i = r_u[rows], r_i[rows]
    t0 = (roc(np.ones(len(cu)))[u] * V[i]).sum(1); ta = (roc(np.exp(np.minimum((cut - ct) / (10 * 86400.0), 30)))[u] * V[i]).sum(1)
    return np.column_stack([t0, ta, ta - t0]).astype(np.float32)
cache = f"{OUT}/newcols.npz"
if not os.path.exists(cache):
    Rtr = np.load(f"{D}/v_Rtr.npy"); parts, Rs = [], []
    for d in (1, 2, 3):
        c = T0 + d * DAY; rr = rows_of(train_events(c, C4)); Rs.append(rr); parts.append(feats(c, rr)); print(f"frame C{d}: {len(rr):,} rows", flush=True)
    Rcat = np.concatenate(Rs); assert len(Rcat) == len(Rtr) and (Rcat == Rtr).all(), "frame reconstruction != v_Rtr"
    Rva = np.load(f"{D}/v_Rva.npy"); Fva = feats(C4, Rva)
    np.savez(cache, tr=np.concatenate(parts), va=Fva); print("new columns cached (frame rows reproduce v_Rtr exactly)", flush=True)
Z = np.load(cache); cols = open(f"{D}/v_cols.txt").read().split()
Xtr = np.load(f"{D}/v_Xtr.npy", mmap_mode="r"); Xva = np.load(f"{D}/v_Xva.npy"); ytr = np.load(f"{D}/v_ytr.npy"); yva = np.load(f"{D}/v_yva.npy")
bb = lambda X: (lambda p: np.log(p / (1 - p)))(np.clip(np.asarray(X[:, cols.index("postU_pclick")], dtype=np.float64), 1e-7, 1 - 1e-7))
itr, iva = bb(Xtr), bb(Xva)
if FEAT: Xtr = np.hstack([np.asarray(Xtr), Z["tr"]]); Xva = np.hstack([Xva, Z["va"]]); names = cols + ["t_r25", "t_anti", "t_dlt"]
else: Xtr = np.asarray(Xtr); names = cols
prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=SEED, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03)
m = lgb.train(prm, lgb.Dataset(Xtr, ytr, init_score=itr, feature_name=names, params={"feature_pre_filter": False}), 1500)
p = m.predict(Xva, raw_score=True) + iva
print(f"R158 FEAT {FEAT} seed {SEED}: val AUC {A(yva, p):.5f}", flush=True)
if FEAT:
    g = m.feature_importance("gain"); print("gain share of new cols:", {n: round(float(g[names.index(n)] / g.sum()), 4) for n in ("t_r25", "t_anti", "t_dlt")}, flush=True)
np.save(f"{OUT}/k24_f{FEAT}_s{SEED}_va.npy", p)
