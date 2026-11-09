#!/usr/bin/env python3
"""Assumption-light probe model (docs/PROBE_TRANSFORMER.md sections 4-6 and 14).

No sphere, no 8 dimensions, no taste vectors from the pipeline: item embeddings are learned from scratch. For each
event the model sees the 10 candidates, the user's last 20 clicks (history column) and the items shown but skipped in
the user's previous 3 events. Each candidate attends to the clicked history and to the skipped items (target
attention); a dot-product term plus a small MLP give its utility; a no-click utility comes from pooled history. Item embeddings start from a plain truncated SVD of the click matrix (generic MF).
Trained on every event before the VAL_DAY=4 cutoff minus its last day, which is used for early stopping, with an exact 11-way softmax (10 candidates + no click), no negative
sampling.

Evaluated on the pipeline's own VAL_DAY=4 validation rows (ovn_Rva) of the same data folder:
  - the probe alone (within-event and global AUC);
  - the probe combined with the pipeline's LightGBM, 2-fold cross-fitted by event, paired bootstrap of the gain:
    within-event via a conditional logit on [LightGBM logit, probe utility], global via a row-level logistic
    regression on [LightGBM logit, probe log-probability].
Run on real data and on the pinned twin: a gain on real data only means real structure our model lacks; a gain on
both means a better estimator.

  python probe.py data             # real
  python probe.py data/twin_b5.75  # pinned twin
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

D = sys.argv[1]
EPOCHS = int(os.environ.get("EPOCHS", 4)); DIM = int(os.environ.get("DIM", 32)); SEED = int(os.environ.get("SEED", 0))
torch.manual_seed(SEED); torch.set_num_threads(12); rng = np.random.default_rng(SEED)
DAY, T0 = 86400, 1737331200
c = T0 + 4 * DAY
t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

T = dict(np.load(f"{D}/train.npz")); NI = int(np.load(f"{D}/meta.npz")["n_items"]); PAD = NI
nE = len(T["e_ts"])
rows = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
C = T["r_item"][rows].astype(np.int64); Y = T["r_click"][rows].astype(np.int64)
tgt = np.where(Y.max(1) == 1, Y.argmax(1), 10)

# last 20 clicks (history column), padded on the left
H = np.full((nE, 20), PAD, np.int64); hl = np.diff(T["h_off"])
for j in range(20):
    ok = hl > j
    H[ok, 19 - j] = T["h_item"][T["h_off"][1:][ok] - 1 - j]
# skipped items of the user's previous 3 events (clicked item removed)
order = np.lexsort((T["e_ts"], T["e_user"])); eu = T["e_user"]
prev = np.full(nE, -1); same = eu[order][1:] == eu[order][:-1]; prev[order[1:][same]] = order[:-1][same]
Cs = np.where(Y == 1, PAD, C)
S = np.full((nE, 30), PAD, np.int64); p = prev.copy()
for k in range(3):
    ok = p >= 0
    S[ok, 10 * k:10 * k + 10] = Cs[p[ok]]
    p = np.where(ok, prev[np.maximum(p, 0)], -1)
REP = (C[:, :, None] == H[:, None, :]).any(2).astype(np.float32)
tr_all = np.where(T["e_ts"] < c)[0]
es = tr_all[T["e_ts"][tr_all] >= c - DAY]                                 # early-stopping set: last training day
tr = tr_all[T["e_ts"][tr_all] < c - DAY]
Rva = np.load(f"{D}/ovn_Rva.npy"); yva = np.load(f"{D}/ovn_yva.npy").reshape(-1, 10)
va = T["r_ev"][Rva].reshape(-1, 10)[:, 0]
assert (C[va] == T["r_item"][Rva].reshape(-1, 10)).all(), "validation candidate order differs from the cache"
log(f"{D}: {len(tr):,} training events, {len(es):,} early-stopping events (day 3-4), {len(va):,} validation events")

# generic initialisation for the item embeddings: truncated SVD of the user x item click matrix before day 3
# (plain matrix factorisation; no sphere, no centring, no fine-tuning)
import scipy.sparse as sp
from scipy.sparse.linalg import svds
hu = eu[np.repeat(np.arange(nE), hl)]
key = np.unique((hu.astype(np.int64) * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
lu_ = (key // 2**21) // NI; li_ = (key // 2**21) % NI; lt_ = (key % 2**21) * 60 + T["h_ts"].min()
k_ = lt_ < c - DAY
Xm = sp.csr_matrix((np.ones(k_.sum()), (lu_[k_], li_[k_])), shape=(eu.max() + 1, NI)); Xm.data = np.log1p(Xm.data)
_, s_, Vt_ = svds(Xm.astype(np.float64), k=DIM, random_state=0)
V_init = (Vt_.T * np.sqrt(s_)).astype(np.float32); V_init /= V_init.std() / 0.1


class Probe(nn.Module):
    def __init__(self, d=DIM):
        super().__init__()
        self.E = nn.Embedding(NI + 1, d, padding_idx=PAD); self.b = nn.Embedding(NI + 1, 1, padding_idx=PAD)
        nn.init.zeros_(self.b.weight)
        with torch.no_grad():
            self.E.weight[:NI] = torch.from_numpy(V_init); self.E.weight[PAD].zero_()
        self.drop = nn.Dropout(float(os.environ.get("DROP", 0.3)))
        self.qh, self.kh, self.vh = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.qs, self.ks, self.vs = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(4 * d + 1, 64), nn.ReLU(), nn.Linear(64, 1))
        self.nc = nn.Sequential(nn.Linear(2 * d + 2, 32), nn.ReLU(), nn.Linear(32, 1))
        self.d = d

    def attend(self, cq, toks, mask, q, k, v):
        a = torch.einsum("bjd,btd->bjt", q(cq), k(toks)) / self.d ** 0.5
        a = a.masked_fill(~mask[:, None, :], -1e9)
        w = torch.softmax(a, -1) * mask[:, None, :].any(-1, keepdim=True)   # all-pad rows pool to zero
        return torch.einsum("bjt,btd->bjd", w, v(toks))

    def forward(self, c, h, s, rep):
        ce, he, se = self.drop(self.E(c)), self.drop(self.E(h)), self.drop(self.E(s)); mh, ms = h != PAD, s != PAD
        ph = self.attend(ce, he, mh, self.qh, self.kh, self.vh)
        ps = self.attend(ce, se, ms, self.qs, self.ks, self.vs)
        mean_h = (he * mh[..., None]).sum(1) / mh.sum(1, keepdim=True).clamp(min=1)
        mean_s = (se * ms[..., None]).sum(1) / ms.sum(1, keepdim=True).clamp(min=1)
        z = torch.cat([ce * ph, ce * ps, ce * mean_h[:, None], ce * mean_s[:, None], rep[..., None]], -1)
        u = (ce * ph).sum(-1) - (ce * ps).sum(-1) + self.mlp(z).squeeze(-1) + self.b(c).squeeze(-1)
        n0 = self.nc(torch.cat([mean_h, mean_s, torch.log1p(mh.sum(1, keepdim=True).float()),
                                torch.log1p(ms.sum(1, keepdim=True).float())], -1))
        return torch.cat([u, n0], 1)                                         # (B, 11): candidates, then no click


tt = lambda a: torch.from_numpy(np.ascontiguousarray(a))
m = Probe(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=float(os.environ.get("WD", 1e-2))); lossf = nn.CrossEntropyLoss()


def predict(ev):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ev), 4096):
            e = ev[i:i + 4096]
            out.append(m(tt(C[e]), tt(H[e]), tt(S[e]), tt(REP[e])).numpy())
    m.train(); return np.concatenate(out)


def within(Sc, Yc):
    hs = Yc.max(1) == 1; Sx = Sc[hs]; sc = (Sx * Yc[hs]).sum(1)[:, None]
    return ((sc > Sx) + 0.5 * (sc == Sx)).sum(1) / 9 - 1 / 18


best = (-1, None, 0)
for ep in range(EPOCHS):
    perm = rng.permutation(tr); tot = 0.0
    for i in range(0, len(perm), 1024):
        e = perm[i:i + 1024]
        loss = lossf(m(tt(C[e]), tt(H[e]), tt(S[e]), tt(REP[e])), tt(tgt[e]))
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(e)
    Le = predict(es); w_es = within(Le[:, :10], Y[es]).mean()
    log(f"epoch {ep + 1}: train loss {tot / len(perm):.4f}  early-stop within {w_es:.4f}")
    if w_es > best[0]:
        best = (w_es, {k: v.clone() for k, v in m.state_dict().items()}, ep + 1)
    elif ep + 1 - best[2] >= 3:
        break
m.load_state_dict(best[1]); log(f"best epoch {best[2]} (early-stop within {best[0]:.4f})")
L = predict(va); lp = L - np.logaddexp.reduce(L, 1, keepdims=True)

# ---------------------------------------------------------------- combine with the pipeline's LightGBM
pl = np.load(f"{D}/ovn_pva_lgb.npy").reshape(-1, 10)
lg = np.log(np.clip(pl, 1e-7, 1 - 1e-7) / (1 - np.clip(pl, 1e-7, 1 - 1e-7)))
U = L[:, :10]; LP = lp[:, :10]
fold = rng.random(len(va)) < 0.5


def clogit(F, Yc):
    def nll(t):
        u = F @ t; u = u - u.max(1, keepdims=True); pr = np.exp(u); pr /= pr.sum(1, keepdims=True)
        return -np.log((pr * Yc).sum(1) + 1e-30).sum(), -np.einsum("nk,nkf->f", Yc - pr, F)
    return minimize(nll, np.r_[1.0, 0.0], jac=True, method="L-BFGS-B").x


hs = yva.max(1) == 1
Fw = np.stack([lg, U], 2); Sw = np.zeros_like(lg); ww = []
for f in (True, False):
    a, b = (fold == f) & hs, fold != f
    t = clogit(Fw[a], yva[a]); Sw[b] = Fw[b] @ t; ww.append(t[1] / t[0])
d_w = within(Sw, yva) - within(lg, yva)

Fg = np.stack([lg.ravel(), LP.ravel()], 1); Sg = np.zeros(lg.size); fr = np.repeat(fold, 10)
for f in (True, False):
    lr = LogisticRegression(C=1e3, max_iter=500).fit(Fg[fr == f], yva.ravel()[fr == f])
    Sg[fr != f] = lr.decision_function(Fg[fr != f])
Sg = Sg.reshape(-1, 10)
ne = len(va); bw, bg = [], []
for _ in range(200):
    i = rng.integers(0, ne, ne)
    bg.append(roc_auc_score(yva[i].ravel(), Sg[i].ravel()) - roc_auc_score(yva[i].ravel(), lg[i].ravel()))
j = rng.integers(0, len(d_w), (200, len(d_w)))
bw = d_w[j].mean(1)
log(f"probe alone: within {within(U, yva).mean():.4f}, global {roc_auc_score(yva.ravel(), LP.ravel()):.4f}  |  "
    f"LightGBM: within {within(lg, yva).mean():.4f}, global {roc_auc_score(yva.ravel(), lg.ravel()):.4f}")
log(f"LightGBM + probe, within gain {d_w.mean():+.5f} [{np.percentile(bw, 2.5):+.5f}, {np.percentile(bw, 97.5):+.5f}] "
    f"(probe weight / LightGBM weight {np.mean(ww):+.3f})")
log(f"LightGBM + probe, global gain {np.mean(bg):+.5f} [{np.percentile(bg, 2.5):+.5f}, {np.percentile(bg, 97.5):+.5f}]")
np.save(f"{D}/probe_val_logits.npy", L)
