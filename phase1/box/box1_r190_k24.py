#!/usr/bin/env python3
"""box1 R190 SECOND ARM (box5 18:56): residual base = a K24 LightGBM proxy that scores EVERY labelled event in the window.
The K24 caches were built with TARGETS=all: the training frame at cut c holds every event in [c, c + 1 day) (features as of c) plus each user's
first event in [c, END). Frames are reconstructed exactly (asserted == the cache's Rtr order).
  side d6: cache box/work/k24/d6_ (cuts C1..C5, END C6); window [C4, C6); proxy trained on frame rows whose EVENT ts < C4 (cuts C1..C3,
           no window label enters); window events scored from their own day's frame (C4 or C5).
  side ev: cache box/work/k24/final_ (cuts C1..C6, END C7); window [C5, C7); proxy trained on rows with event ts < C5; scored from frames C5 / C6.
Proxy = LightGBM pipeline BAG_CFGS[0] (31 leaves, min_data 1000, ff 0.4, lr 0.03, 1500 rounds), seed 0. Event residual = hasclick - min(1, sum_i p_i).
R_u = sum_e w_e res_e / (sum_e w_e + k), w_e = 2^(-(cut - t_e) / h d), h 3, k 2 (box5's registered config); others record. Users without -> 0."""
import hashlib, os, sys, time
import lightgbm as lgb, numpy as np
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
SIDE = sys.argv[1]; NT = int(os.environ.get("NT", 40))
T0, DAY = 1737331200, 86400; C = lambda d: T0 + d * DAY
T = np.load("data/train.npz"); ets, eu = T["e_ts"], T["e_user"].astype(np.int64); r_ev = T["r_ev"]
pre, ncut, END, cut, w0 = ("box/work/k24/d6_", 5, C(6), C(6), C(4)) if SIDE == "d6" else ("box/work/k24/final_", 6, C(7), C(7), C(5))
def first_events(c, end):
    m = np.where((ets >= c) & (ets < end))[0]; _, f = np.unique(eu[m], return_index=True); return m[f]
def rows_of(evs):
    sel = np.zeros(len(ets), bool); sel[evs] = True; rr = np.where(sel[r_ev])[0]; return rr[np.argsort(r_ev[rr], kind="stable")]
Rtr = np.load(pre + "Rtr.npy"); seg = []
for d in range(1, ncut + 1):
    c = C(d); rr = rows_of(np.union1d(first_events(c, END), np.where((ets >= c) & (ets < c + DAY))[0])); seg.append(np.full(len(rr), c))
    say(f"frame cut day {d}: {len(rr):,} rows")
fc = np.concatenate(seg); assert len(fc) == len(Rtr), (len(fc), len(Rtr))
assert (np.concatenate([rows_of(np.union1d(first_events(C(d), END), np.where((ets >= C(d)) & (ets < C(d) + DAY))[0])) for d in range(1, ncut + 1)]) == Rtr).all()
X = np.load(pre + "Xtr.npy", mmap_mode="r"); y = np.load(pre + "ytr.npy"); rts = ets[r_ev[Rtr]]
tr = rts < w0; sc = (rts >= w0) & (rts < cut) & (rts >= fc) & (rts < fc + DAY)    # window events, scored from their own day's frame
say(f"train rows (event < window) {tr.sum():,}; window rows scored {sc.sum():,} ({sc.sum() // 10:,} events)")
prm = dict(objective="binary", num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, bagging_fraction=0.8, bagging_freq=1,
           verbose=-1, num_threads=NT, seed=0)
itr = np.flatnonzero(tr); isc = np.flatnonzero(sc)
m = lgb.train(prm, lgb.Dataset(np.asarray(X[itr], np.float32), y[itr]), 1500); say("proxy trained")
p = m.predict(np.asarray(X[isc], np.float32))
ev = r_ev[Rtr[isc]]; ue, inv = np.unique(ev, return_inverse=True)
hc = np.bincount(inv, y[isc]).clip(0, 1); ep = np.minimum(1.0, np.bincount(inv, p)); res = hc - ep
from sklearn.metrics import roc_auc_score as A
say(f"proxy row AUC on window rows {A(y[isc], p):.5f}; events {len(ue):,}, mean has-click {hc.mean():.4f} vs mean sum p {ep.mean():.4f}")
NU = 54456; u = eu[ue]; t = ets[ue]; out = {}
for h in (1, 3):
    w = 2.0 ** (-(cut - t) / (h * DAY)); num = np.bincount(u, w * res, minlength=NU); den = np.bincount(u, w, minlength=NU)
    for k in (2, 5): out[(h, k)] = num / (den + k)
md5 = lambda f: hashlib.md5(open(f, "rb").read()).hexdigest()[:8]
if SIDE == "d6":
    rows = np.load("box/work/walk/d6in/box5_d6_rows.npy").astype(np.int64); tu = T["r_user"][rows].astype(np.int64); assert ets[r_ev[rows]].min() >= C(6)
else:
    E = np.load("data/eval.npz", allow_pickle=True); P = np.load("adx/pool_rg/pool_r6_rg.npz", allow_pickle=True)
    pos = {r: i for i, r in enumerate(E["r_rowid"].astype(str))}; perm = np.array([pos[r] for r in P["ev_rowid"].astype(str)]); tu = E["r_user"][perm].astype(np.int64); invp = np.argsort(perm)
for (h, k), R in out.items():
    x = R[tu].astype(np.float32); f = f"box/work/r190/box1_r190k24_h{h}k{k}_{SIDE}.npy"; np.save(f, x); extra = ""
    if SIDE == "ev":
        fe = f.replace("_ev.npy", "_ev_evalorder.npy"); np.save(fe, x[invp]); extra = f" | eval-order {md5(fe)}"
    say(f"{SIDE} h{h} k{k}: nonzero {(x != 0).mean():.4f} sd {x.std():.4f} md5 {md5(f)}{extra}" + ("  <- REGISTERED" if (h, k) == (3, 2) else ""))
