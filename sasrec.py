#!/usr/bin/env python3
"""A faithful SASRec (Kang & McAuley 2018) for this dataset, used as a candidate scorer and blend component.

Causal self-attention over the user's ordered click history (last MAXLEN clicks), tied item embeddings, trained to
predict the next clicked item with BCE over one sampled negative per position. Item embeddings are initialised from the
8-dim sphere taste vectors (lifted to d_model) but free to move, with weight decay + validation early stopping, so order
and learned interactions get a fair chance without the silent over-fit of free embeddings from scratch.

At evaluation, the final-position representation r scores a candidate i by sigmoid(r . E[i] + b_i); we report its own
AUC on the eval slates and its paired blend gain over the current best (backbone LightGBM).

  python sasrec.py val <cache_prefix>   # e.g. v4psk_ (eval-like split) or psk_ (day-6 split)
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

torch.set_num_threads(14); torch.manual_seed(int(os.environ.get("SEED", 0)))
F32 = np.float32; DAY, T0 = 86400, 1737331200
PRE = sys.argv[2] if len(sys.argv) > 2 else "v4psk_"
VAL_DAY = 4 if PRE.startswith("v4") else 6
c = T0 + VAL_DAY * DAY
MAXLEN = 50; D = int(os.environ.get("D", 64)); EPOCHS = int(os.environ.get("EPOCHS", 25))
WD = float(os.environ.get("WD", 1e-4)); DROP = float(os.environ.get("DROP", 0.2))
NU, NI = 54456, 50000
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz")); T["r_ts"] = T["e_ts"][T["r_ev"]]

# ---- 8-dim sphere item vectors (fine-tuned at this cutoff) as the item-embedding initialiser
z = np.load(f"data/ft_c{c}_k14_r0.4_c0.35_e8.npz"); Vf = z["V"]; Vc = Vf - Vf.mean(0)
W = np.linalg.svd(Vc, full_matrices=False)[2][:8]; Vs = Vc @ W.T; Vs = (Vs / np.linalg.norm(Vs, axis=1, keepdims=True)).astype(F32)

# ---- per-user ordered click sequences from the reconstructed click log, strictly before c
hu = np.concatenate([T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))],
                     E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]])
hi = np.concatenate([T["h_item"], E["h_item"]]); hts = np.concatenate([T["h_ts"], E["h_ts"]])
key = np.unique((hu.astype(np.int64) * NI + hi) * 2**21 + (hts - hts.min()) // 60)
lu = ((key // 2**21) // NI).astype(np.int64); li = ((key // 2**21) % NI).astype(np.int64); lt = (key % 2**21) * 60 + hts.min()
k = lt < c; lu, li, lt = lu[k], li[k], lt[k]
o = np.lexsort((lt, lu)); lu, li = lu[o], li[o]
bnd = np.r_[0, np.flatnonzero(np.diff(lu)) + 1, len(lu)]
seqs = {int(lu[s]): li[s:e] for s, e in zip(bnd[:-1], bnd[1:])}

# ---- training sequences (users with >=2 clicks): pad/truncate to MAXLEN, target = shifted-by-one
train_u = [u for u, s in seqs.items() if len(s) >= 2]
S = np.zeros((len(train_u), MAXLEN), np.int64); Pos = np.zeros((len(train_u), MAXLEN), np.int64)
for r, u in enumerate(train_u):
    s = seqs[u][-(MAXLEN + 1):]
    inp, tgt = s[:-1], s[1:]
    S[r, MAXLEN - len(inp):] = inp + 1          # 0 = pad; items shifted by +1
    Pos[r, MAXLEN - len(tgt):] = tgt + 1
print(f"train users {len(train_u):,}  clicks {len(li):,}", flush=True)

# ---- eval-like slates: last-MAXLEN history per event, 10 candidates, labels
Rva = np.load(f"data/{PRE}Rva.npy"); yva = np.load(f"data/{PRE}yva.npy")
ev = T["r_ev"][Rva].reshape(-1, 10)[:, 0]; cand = T["r_item"][Rva].reshape(-1, 10)
Hv = np.zeros((len(ev), MAXLEN), np.int64); off = T["h_off"]
for r, e in enumerate(ev):
    h = T["h_item"][off[e]:off[e + 1]][-MAXLEN:]
    Hv[r, MAXLEN - len(h):] = h + 1
Y = yva.reshape(-1, 10); has = Y.max(1) == 1


class SASRec(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(NI + 1, D, padding_idx=0)
        lift = np.zeros((NI + 1, D), F32); lift[1:, :8] = Vs * 2.0
        with torch.no_grad():
            self.emb.weight.copy_(torch.from_numpy(lift) + 0.01 * torch.randn(NI + 1, D))
            self.emb.weight[0].zero_()
        self.pos = nn.Embedding(MAXLEN, D)
        self.drop = nn.Dropout(DROP)
        lay = nn.TransformerEncoderLayer(D, 2, 2 * D, DROP, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, 2)
        self.bias = nn.Parameter(torch.zeros(NI + 1))

    def seq_repr(self, S):
        pad = S == 0
        x = self.drop(self.emb(S) + self.pos.weight[None])
        mask = torch.triu(torch.ones(MAXLEN, MAXLEN, dtype=torch.bool), 1)
        out = self.enc(x, mask=mask, src_key_padding_mask=pad)        # B,L,D
        return torch.nan_to_num(out)

    def forward_train(self, S, Pos, neg):
        r = self.seq_repr(S); m = Pos != 0
        pos_s = (r * self.emb(Pos)).sum(-1) + self.bias[Pos]
        neg_s = (r * self.emb(neg)).sum(-1) + self.bias[neg]
        return pos_s[m], neg_s[m]

    def score_last(self, S, C):
        r = self.seq_repr(S)[:, -1]                                    # B,D final position
        r = torch.nan_to_num(r)                                        # empty-history rows are all-pad -> NaN
        empty = (S != 0).sum(1, keepdim=True) == 0
        r = torch.where(empty, torch.zeros_like(r), r)
        return (r[:, None, :] * self.emb(C)).sum(-1) + self.bias[C]


def evaluate(m):
    m.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(Hv), 4096):
            out.append(torch.sigmoid(m.score_last(torch.from_numpy(Hv[s:s + 4096]), torch.from_numpy(cand[s:s + 4096] + 1))).numpy())
    P = np.concatenate(out); r = P.argsort(1).argsort(1)
    return roc_auc_score(yva.ravel(), P.ravel()), (r[has][Y[has] == 1]).mean() / 9, P.ravel()


m = SASRec(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=WD)
St = torch.from_numpy(S); Pt = torch.from_numpy(Pos); n = len(S); bs = 256; rng = np.random.default_rng(0)
best = (0, None)
for ep in range(EPOCHS):
    m.train(); t0 = time.time(); perm = torch.randperm(n); tot = 0.0
    for s in range(0, n, bs):
        idx = perm[s:s + bs]; Sb, Pb = St[idx], Pt[idx]
        neg = torch.from_numpy(rng.integers(1, NI + 1, size=tuple(Sb.shape)))
        ps, ns = m.forward_train(Sb, Pb, neg)
        loss = -(torch.log(torch.sigmoid(ps) + 1e-8).mean() + torch.log(1 - torch.sigmoid(ns) + 1e-8).mean())
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
    if (ep + 1) % 3 == 0 or ep < 2:
        g, w, P = evaluate(m)
        if g > best[0]:
            best = (g, P)
        print(f"epoch {ep+1}: loss {tot/n:.4f}  val global {g:.5f}  within {w:.5f}  ({time.time()-t0:.0f}s)", flush=True)

gb, Pbest = best
bb = rankdata(np.load(f"data/{PRE}bb_va.npy")); sr = rankdata(Pbest); yv = yva
ne = len(yv) // 10; Ym = yv.reshape(ne, 10); rng2 = np.random.default_rng(1)
def paired(a, b):
    d = [roc_auc_score(Ym[i].ravel(), b.reshape(ne, 10)[i].ravel()) - roc_auc_score(Ym[i].ravel(), a.reshape(ne, 10)[i].ravel())
         for i in (rng2.integers(0, ne, ne) for _ in range(200))]
    return f"{np.mean(d):+.5f} (95% CI {np.percentile(d, 2.5):+.5f} .. {np.percentile(d, 97.5):+.5f})"
print(f"\nSASRec best global {gb:.5f} | backbone {roc_auc_score(yv, bb):.5f} | rank corr {np.corrcoef(sr, bb)[0,1]:.4f}")
for wn in (0.1, 0.2, 0.3):
    b = (1 - wn) * bb + wn * sr; print(f"  blend backbone+{wn}*SASRec: {roc_auc_score(yv, b):.5f}  vs backbone {paired(bb, b)}")
