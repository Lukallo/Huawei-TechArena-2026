#!/usr/bin/env python3
"""box4 N1 CATEGORY-AWARE MNL (pre-registered 0268cd77). One joint slate MNL per event, 10 candidates + an outside option:
  U_ij = beta * t_ij + w[seg(u), grp(i)] + b_i,   U_out = c[seg(u)],   softmax over the 11;
  loss = - sum_clicked log p_ij - [no click] log p_out;  t = the K24 cache's postJ (standardised on the training rows).
  grp(i) = argmax NMF-20 item factor on the pre-cut user x item IMPRESSION matrix (sklearn NMF, seed 0);
  seg(u) = MiniBatchKMeans(20, seed 0) on each user's normalised pre-cut impression mix over the 20 groups; no impressions -> 20 ('cold').
Fit: Adam on the cache's TRAINING frames (labels < cut), L2 1e-3 on w and b, 6 epochs, 4096 events / batch, seed 0. No val labels.
  MODE=val  -> box/work/n1/n1_va_pool.npy (log p_ij, POOL va_rowidx order) + within-event AUC record
  MODE=final -> box/work/n1/n1_ev_pool.npy (POOL ev_rowid order = CSV order)
"""
import os, time
import numpy as np, scipy.sparse as sp, torch
from sklearn.decomposition import NMF
from sklearn.cluster import MiniBatchKMeans

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
MODE = os.environ.get("MODE", "val"); DAY, T0 = 86400, 1737331200; NU, NI = 54456, 50000; KG = 20; KS = 20
CUT, PRE, TE, RTE = (T0 + 4 * DAY, "v_", "v_Xva", "v_Rva") if MODE == "val" else (T0 + 7 * DAY, "final_", "final_Xev", "final_Rev")
D = "box/work/k24/"; O = "box/work/n1/"; os.makedirs(O, exist_ok=True); torch.manual_seed(0); torch.set_num_threads(int(os.environ.get("N_THREADS", 24)))
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); rts = T["e_ts"][T["r_ev"]]; pre = rts < CUT
M = sp.csr_matrix((np.ones(pre.sum(), np.float32), (T["r_user"][pre], T["r_item"][pre])), shape=(NU, NI)); M.sum_duplicates()
H = NMF(KG, init="nndsvda", random_state=0, max_iter=200).fit(M).components_; grp = H.argmax(0); grp[np.asarray(M.sum(0)).ravel() == 0] = 0
log(f"NMF-{KG} groups: sizes {np.bincount(grp, minlength=KG).tolist()}")
mix = np.zeros((NU, KG)); np.add.at(mix, (T["r_user"][pre], grp[T["r_item"][pre]]), 1.0); has = mix.sum(1) > 0
seg = np.full(NU, KS); seg[has] = MiniBatchKMeans(KS, random_state=0, n_init=3, batch_size=8192).fit_predict(mix[has] / mix[has].sum(1, keepdims=True))
log(f"segments: {np.bincount(seg, minlength=KS + 1).tolist()}")

cols = open(D + PRE + "cols.txt").read().split(); jt = cols.index("postJ")
Xtr = np.load(D + PRE + "Xtr.npy", mmap_mode="r"); ytr = np.load(D + PRE + "ytr.npy"); Rtr = np.load(D + PRE + "Rtr.npy")
assert len(Rtr) % 10 == 0; ev = T["r_ev"][Rtr].reshape(-1, 10); assert (ev == ev[:, :1]).all()
ttr = np.asarray(Xtr[:, jt], np.float64); mu, sd = ttr.mean(), ttr.std()
def tens(t, u, i):
    return (torch.tensor(((t - mu) / sd).reshape(-1, 10), dtype=torch.float32), torch.tensor(seg[u].reshape(-1, 10)[:, 0]),
            torch.tensor(grp[i].reshape(-1, 10)), torch.tensor(i.reshape(-1, 10)))
tt, su, gi, ii = tens(ttr, T["r_user"][Rtr], T["r_item"][Rtr]); yy = torch.tensor(ytr.reshape(-1, 10), dtype=torch.float32); NE = len(tt)
# N1b (box4 0541cc74): b_i = bg[grp(i)] + d_i, penalty LAM * (|W|^2 + |d|^2) / NE per event (shrinks b to its group mean, w to 0);
# HOLD=1: fit on frames C1-C2 only and report the NLL on frame C3 (labels < cut; the pre-cut holdout that picks LAM)
LAM = float(os.environ.get("LAM", 1e-3)); HOLD = os.environ.get("HOLD") == "1"
fr = np.r_[0, np.cumsum(np.diff(T["e_ts"][ev[:, 0]]) < 0)]; assert fr.max() == (2 if MODE == "val" else 5), fr.max()
tr_ev = torch.tensor(np.flatnonzero(fr < fr.max()) if HOLD else np.arange(NE)); ho_ev = torch.tensor(np.flatnonzero(fr == fr.max()))
beta = torch.zeros(1, requires_grad=True); W = torch.zeros(KS + 1, KG, requires_grad=True); bg = torch.zeros(KG, requires_grad=True)
b = torch.zeros(NI, requires_grad=True); c = torch.zeros(KS + 1, requires_grad=True); opt = torch.optim.Adam([beta, W, bg, b, c], lr=0.05)
def logits(t, s, g, i):
    U = beta * t + W[s[:, None], g] + bg[g] + b[i]; return torch.cat([U, c[s][:, None]], 1)
def nll_of(j):
    lp = torch.log_softmax(logits(tt[j], su[j], gi[j], ii[j]), 1); y = yy[j]
    return (-(y * lp[:, :10]).sum() - ((y.sum(1) == 0).float() * lp[:, 10]).sum()).item() / len(j)
for ep in range(6):
    perm = tr_ev[torch.randperm(len(tr_ev))]; tot = 0.0
    for k in range(0, len(perm), 4096):
        j = perm[k:k + 4096]; lp = torch.log_softmax(logits(tt[j], su[j], gi[j], ii[j]), 1); y = yy[j]
        nll = -(y * lp[:, :10]).sum() - ((y.sum(1) == 0).float() * lp[:, 10]).sum()
        loss = nll / len(j) + LAM * (W.pow(2).sum() + b.pow(2).sum()) / len(perm)
        opt.zero_grad(); loss.backward(); opt.step(); tot += nll.item()
    log(f"epoch {ep + 1}: train NLL / event {tot / len(perm):.4f}  beta {beta.item():+.3f}  w sd {W.detach().std():.3f}  c mean {c.detach().mean():+.3f}")

if HOLD:
    with torch.no_grad(): print(f"HOLDOUT LAM {LAM}: frame-C3 NLL / event {nll_of(ho_ev):.5f}", flush=True)
    raise SystemExit(0)
Xte = np.load(D + TE + ".npy", mmap_mode="r"); Rte = np.load(D + RTE + ".npy"); S = E if MODE == "final" else T
ev2 = S["r_ev"][Rte].reshape(-1, 10); assert (ev2 == ev2[:, :1]).all()
t2, s2, g2, i2 = tens(np.asarray(Xte[:, jt], np.float64), S["r_user"][Rte], S["r_item"][Rte])
with torch.no_grad():
    lp = torch.log_softmax(logits(t2, s2, g2, i2), 1)[:, :10].numpy().ravel().astype(np.float64)
P = np.load("adx/pool_rg/pool_r6_rg.npz")
if MODE == "val":
    vri = P["va_rowidx"]; o = np.argsort(Rte); ix = np.searchsorted(Rte[o], vri); assert np.array_equal(Rte[o][ix], vri); out = lp[o][ix]
    y = P["y_va"].astype(np.int8); tj = np.asarray(Xte[:, jt], np.float64)[o][ix]
    def wauc(s):   # mean within-event AUC over events with >= 1 click and >= 1 non-click
        s, yv = s.reshape(-1, 10), y.reshape(-1, 10); a = []
        for k in range(len(s)):
            p, n = s[k][yv[k] == 1], s[k][yv[k] == 0]
            if len(p) and len(n): a.append((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())
        return np.mean(a)
    log(f"within-event AUC: N1 {wauc(out):.5f} vs postJ alone {wauc(tj):.5f}")
else:
    rid = E["r_rowid"][Rte].astype(str); want = P["ev_rowid"].astype(str); pos = {r: k for k, r in enumerate(rid)}
    out = lp[np.array([pos[r] for r in want])]
np.save(O + f"n1_{'va' if MODE == 'val' else 'ev'}_pool{os.environ.get('SFX', '')}.npy", out); log(f"N1_DONE {MODE}: {len(out):,} rows, mean {out.mean():+.3f} sd {out.std():.3f}")
