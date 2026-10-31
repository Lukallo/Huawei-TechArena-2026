#!/usr/bin/env python3
"""Q14 step 1: SGNS item2vec (skip-gram, negative sampling) on each user's pre-cutoff click sequence, VAL_DAY=4.
gensim is not in the venv, so this is a small torch SGNS with the word2vec recipe: dynamic window 5, negative 8
from unigram^0.75, frequent-token subsampling t=1e-4, linear lr decay.

Leak: training sequences use only clicks with time < c4 (event histories filtered by h_ts < c4, plus logged train
clicks in events with e_ts < c4). Per-row features use the val event's own history (given at eval) and the
candidate item. Labels of val rows never enter.
Writes data/r6b_q14_va.npz: per dim D in DIMS: cos to mean history, max cos, mean cos to last 3, in-out dot to
mean history and to last click (the order-aware next-click score), each with in-slate _dmax.
  DIMS=16,32 EPOCHS=5 python r6b_q14_sgns.py
"""
import os
import time

import numpy as np
import torch

T0, DAY = 1737331200, 86400
C4 = T0 + 4 * DAY
NI = 50000
F32 = np.float32
MON = None


def sequences(T):
    ev_of_h = np.repeat(np.arange(len(T["e_user"])), np.diff(T["h_off"]))
    hu = T["e_user"][ev_of_h].astype(np.int64); hi = T["h_item"].astype(np.int64); ht = T["h_ts"]
    m = ht < C4; hu, hi, ht = hu[m], hi[m], ht[m]
    rc = (T["r_click"] == 1) & (T["e_ts"][T["r_ev"]] < C4)
    cu = T["r_user"][rc].astype(np.int64); ci = T["r_item"][rc].astype(np.int64); ct = T["e_ts"][T["r_ev"][rc]]
    # history entries first: dedupe exact (u, i, t); logged clicks are added only if (u, i) has no history entry
    # within 1 day (the same click seen through a later history)
    k = np.unique(np.stack([hu, hi, ht], 1), axis=0)
    hk = set(zip(k[:, 0].tolist(), k[:, 1].tolist(), (k[:, 2] // DAY).tolist()))
    add = np.array([not ((a, b, t // DAY) in hk or (a, b, t // DAY - 1) in hk or (a, b, t // DAY + 1) in hk)
                    for a, b, t in zip(cu.tolist(), ci.tolist(), ct.tolist())], bool)
    print(f"history clicks < c4 (unique) {len(k):,}; logged clicks < c4 {len(cu):,}, new {add.sum():,}", flush=True)
    U = np.r_[k[:, 0], cu[add]]; I = np.r_[k[:, 1], ci[add]]; Ts = np.r_[k[:, 2], ct[add]]
    o = np.lexsort((Ts, U)); U, I = U[o], I[o]
    starts = np.r_[0, np.flatnonzero(np.diff(U)) + 1, len(U)]
    return I, starts


def pairs_epoch(I, starts, keep_p, rng, win=5):
    keep = rng.random(len(I)) < keep_p[I]
    seq_id = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    I2, sid = I[keep], seq_id[keep]
    out_c, out_x = [], []
    b = rng.integers(1, win + 1, len(I2))  # dynamic window per centre token
    for off in range(1, win + 1):
        ok = (sid[off:] == sid[:-off])
        for c_, x_, bb in ((I2[off:], I2[:-off], b[off:]), (I2[:-off], I2[off:], b[:-off])):
            m = ok & (bb >= off)
            out_c.append(c_[m]); out_x.append(x_[m])
    c = np.concatenate(out_c); x = np.concatenate(out_x); p = rng.permutation(len(c))
    return c[p], x[p]


def train_sgns(I, starts, D, epochs, seed=0, neg=8, bs=16384, lr0=0.025):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cnt = np.bincount(I, minlength=NI).astype(np.float64)
    f = cnt / cnt.sum(); t = 1e-4
    keep_p = np.where(cnt > 0, np.minimum(1.0, np.sqrt(t / np.maximum(f, 1e-12)) + t / np.maximum(f, 1e-12)), 0)
    noise = torch.tensor(cnt ** 0.75 / (cnt ** 0.75).sum())
    Win = torch.nn.Embedding(NI, D, sparse=True); Wout = torch.nn.Embedding(NI, D, sparse=True)
    ADAM = os.environ.get("OPT", "adam") == "adam"
    if ADAM:  # SGD with batched pairs under-trains badly here (within 0.52 at 5 epochs); SparseAdam lr 0.01, bs 8192
        bs, lr0 = 8192, float(os.environ.get("LR", 0.01))
        torch.nn.init.normal_(Win.weight, std=0.1); torch.nn.init.normal_(Wout.weight, std=0.1)
        opt = torch.optim.SparseAdam(list(Win.parameters()) + list(Wout.parameters()), lr=lr0)
    else:
        torch.nn.init.uniform_(Win.weight, -0.5 / D, 0.5 / D); torch.nn.init.zeros_(Wout.weight)
        opt = torch.optim.SGD(list(Win.parameters()) + list(Wout.parameters()), lr=lr0)
    est = None; step = 0
    for ep in range(epochs):
        c, x = pairs_epoch(I, starts, keep_p, rng)
        if est is None:
            est = len(c) * epochs // bs + 1
        tl = 0.0; t0 = time.time()
        for s in range(0, len(c), bs):
            cc = torch.from_numpy(c[s:s + bs]); xx = torch.from_numpy(x[s:s + bs])
            ng = torch.multinomial(noise, len(cc) * neg, replacement=True).view(len(cc), neg)
            vi = Win(cc); vo = Wout(xx); vn = Wout(ng)
            pos = torch.nn.functional.logsigmoid((vi * vo).sum(1))
            nn_ = torch.nn.functional.logsigmoid(-(vn @ vi.unsqueeze(2)).squeeze(2)).sum(1)
            loss = -(pos + nn_).mean()
            for g in opt.param_groups:
                if ADAM:  # constant for the first half, then linear decay to 10%
                    g["lr"] = lr0 * min(1.0, max(0.1, 2 * (1 - step / est)))
                else:
                    g["lr"] = max(lr0 * (1 - step / est), lr0 * 1e-3) * len(cc)  # per-pair SGD step (mean loss)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1; tl += float(loss.detach()) * len(cc)
        msg = f"  D={D} epoch {ep}: pairs {len(c):,} loss {tl / len(c):.4f} ({time.time() - t0:.0f}s)"
        if MON is not None and (ep % 5 == 4 or ep == epochs - 1):  # diagnostic only; epochs are fixed in advance
            msg += f"  [val within cos {MON(Win.weight.detach().numpy(), Wout.weight.detach().numpy(), cnt):.4f}]"
        print(msg, flush=True)
    return Win.weight.detach().numpy().astype(F32), Wout.weight.detach().numpy().astype(F32), cnt


def row_feats(T, R, Win, Wout, cnt, tag):
    ev = T["r_ev"][R]; it = T["r_item"][R].astype(np.int64)
    off = T["h_off"]; lo, hi = off[ev], off[ev + 1]; L = hi - lo
    unit = lambda A: A / (np.linalg.norm(A, axis=-1, keepdims=True) + 1e-9)
    Un = unit(Win); seen = cnt > 0
    Lmax = 20
    idx = np.full((len(R), Lmax), -1, np.int64)
    for j in range(Lmax):
        m = L > j; idx[m, j] = T["h_item"][hi[m] - 1 - j]  # j = 0 is the most recent click
    valid = idx >= 0
    valid &= seen[np.where(valid, idx, 0)]
    D = Win.shape[1]
    ci = Un[it]; co = Wout[it]
    out = {}
    num = np.zeros((len(R), D), F32); nraw = np.zeros((len(R), D), F32)
    mx = np.full(len(R), -2.0, F32); l3 = np.zeros(len(R), F32); n3 = np.zeros(len(R), F32)
    for j in range(Lmax):
        m = valid[:, j]; h = idx[m, j]
        num[m] += Un[h]; nraw[m] += Win[h]
        cs = (Un[h] * ci[m]).sum(1); mx[m] = np.maximum(mx[m], cs)
        if j < 3:
            l3[m] += cs; n3[m] += 1
    nv = valid.sum(1); has = (nv > 0) & seen[it]
    nan = lambda a: np.where(has, a, np.nan).astype(F32)
    out[f"{tag}_cos"] = nan((unit(num) * ci).sum(1))
    out[f"{tag}_max"] = nan(mx)
    out[f"{tag}_l3"] = nan(l3 / np.maximum(n3, 1))
    out[f"{tag}_io"] = nan((nraw / np.maximum(nv, 1)[:, None] * co).sum(1))
    first = np.argmax(valid, 1); hl = idx[np.arange(len(R)), first]
    out[f"{tag}_iolast"] = nan((Win[np.where(has, hl, 0)] * co).sum(1))
    for k in list(out):
        V = out[k].reshape(-1, 10)
        out[k + "_dmax"] = (V - np.nanmax(np.where(np.isnan(V), -np.inf, V), 1, keepdims=True)).ravel().astype(F32)
    return out


if __name__ == "__main__":
    T = dict(np.load("data/train.npz"))
    R = np.load("data/pt2tsf20_Rva.npy")
    assert (T["e_ts"][T["r_ev"][R]] >= C4).all()
    I, starts = sequences(T)
    print(f"users with sequences {len(starts) - 1:,}; tokens {len(I):,}; items {len(np.unique(I)):,}", flush=True)
    dims = [int(d) for d in os.environ.get("DIMS", "16,32").split(",")]
    ep = int(os.environ.get("EPOCHS", 5)); torch.set_num_threads(int(os.environ.get("N_THREADS", 6)))
    feats = {}
    from r5l_q26_resid import within_auc as _w
    _y = np.load("data/pt2tsf20_yva.npy")
    MON = lambda a, b, c: _w(_y, np.nan_to_num(row_feats(T, R, a, b, c, "m")["m_cos"], nan=-9))
    for D in dims:
        Win, Wout, cnt = train_sgns(I, starts, D, ep)
        feats.update(row_feats(T, R, Win, Wout, cnt, f"sg{D}"))
    X = np.load("data/pt2tsf20_Xva.npy", mmap_mode="r"); cols = open("data/pt2tsf20_cols.txt").read().split()
    y = np.load("data/pt2tsf20_yva.npy")
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score as AUC
    from r5l_q26_resid import within_auc
    fth = np.asarray(X[:, cols.index("ft_hist")])
    for k, v in feats.items():
        if k.endswith("_dmax"):
            continue
        ok = ~np.isnan(v)
        vv = np.where(ok, v, np.nanmin(v) - 1)
        print(f"  {k:14s} cover {ok.mean():.3f}  rowAUC {AUC(y, vv):.5f}  within {within_auc(y, vv):.5f}  "
              f"spearman(ft_hist) {spearmanr(v[ok], fth[ok])[0]:+.3f}", flush=True)
    print(f"  ft_hist        within {within_auc(y, fth):.5f}", flush=True)
    np.savez(os.environ.get("OUT", "data/r6b_q14_va.npz"), **feats)
