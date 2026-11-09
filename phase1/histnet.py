#!/usr/bin/env python3
"""HistNet: candidate-to-history attention over FIXED 8-dim sphere taste vectors.

For every candidate we give the network, per history click (last 20): the cosine between the candidate's and the
clicked item's sphere vectors, the log time gap, and an exact-repeat flag. A learned attention pools these tokens
into a user-candidate representation, combined with the engineered features (as in SlateNet) and a slate
transformer. Only rotation-invariant cosines are used, computed with each cutoff's own vectors, so there are no
per-item parameters to overfit and no leakage across cutoffs.

  python histnet.py val <cache_prefix>       e.g. psk_ (day-6 split) or v4psk_ (eval-like split)
  python histnet.py final                     trains on the final cache, writes data/hn_ev_seed{S}.npy
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(14)
SEED = int(os.environ.get("SEED", 1)); torch.manual_seed(SEED)
EPOCHS = int(os.environ.get("EPOCHS", 4))
MODE = sys.argv[1]; PRE = sys.argv[2] if len(sys.argv) > 2 else "final_"
DAY, T0 = 86400, 1737331200
HL = 20
F32 = np.float32
sys.argv = sys.argv[:1]
import pipeline as P  # noqa: E402  (loads data, provides first_events / padded_hist)


def sphere_vectors(c, K=14):
    z = np.load(f"data/ft_c{int(c)}_k{K}_r0.4_c0.35_e8.npz"); V = z["V"]
    Vc = V - V.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
    Vs = Vc @ W.T
    return (Vs / np.linalg.norm(Vs, axis=1, keepdims=True)).astype(F32)


def history_tokens(D, rows, c):
    """(n_events, 10, HL, 3) tokens: cos(candidate, history item), log gap hours, exact repeat; plus pad mask."""
    Vs = sphere_vectors(c)
    ev = D["r_ev"][rows].reshape(-1, 10)[:, 0]
    H, HT, _ = P.padded_hist(D, ev)
    cand = D["r_item"][rows].reshape(-1, 10)
    te = D["e_ts"][ev]
    pad = H < 0
    cos = np.einsum("ekd,ehd->ekh", Vs[cand], Vs[np.maximum(H, 0)])
    gap = np.log1p(np.maximum(te[:, None] - HT, 0) / 3600.0).astype(F32)
    rep = (cand[:, :, None] == H[:, None, :]).astype(F32)
    tok = np.stack([cos, np.broadcast_to(gap[:, None, :], cos.shape), rep], -1).astype(F32)
    tok[np.broadcast_to(pad[:, None, :], cos.shape)] = 0
    return tok, pad


def segments(mode_val, n_rows):
    """Cutoffs and row counts of the cached training matrix (rows are concatenated cutoff by cutoff)."""
    if mode_val:
        vd = int(os.environ.get("VAL_DAY", 6)); end = T0 + vd * DAY; cuts = [T0 + d * DAY for d in range(1, vd)]
    else:
        end = P.CUT; cuts = [T0 + d * DAY for d in range(1, 7)]
    seg = [(c, len(P.first_events(c, end)) * 10) for c in cuts]
    assert sum(n for _, n in seg) == n_rows, (sum(n for _, n in seg), n_rows)
    return seg, end


def prep(X, stats=None):
    X = np.sign(X) * np.log1p(np.abs(X))
    if stats is None:
        stats = (X.mean(0), X.std(0) + 1e-6)
    return np.clip((X - stats[0]) / stats[1], -5, 5).astype(F32), stats


class HistNet(nn.Module):
    def __init__(self, nf, d=64):
        super().__init__()
        self.feat = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, d))
        self.tok = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, d))
        self.att = nn.Sequential(nn.Linear(3, 32), nn.GELU(), nn.Linear(32, 4))   # 4 attention heads over history
        self.mix = nn.Linear(4 * d, d)
        lay = nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.slate = nn.TransformerEncoder(lay, 2)
        self.head = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, tok, pad):
        B = x.shape[0]
        f = self.feat(x)                                            # B,10,d
        t = self.tok(tok)                                           # B,10,H,d
        a = self.att(tok).masked_fill(pad[:, None, :, None], -1e9)  # B,10,H,4
        a = torch.softmax(a, 2)
        pooled = torch.einsum("bkhn,bkhd->bknd", a, t).reshape(B, 10, -1)
        hrep = self.mix(pooled)
        allpad = pad.all(1)[:, None, None]                          # users with no history
        hrep = torch.where(allpad, torch.zeros_like(hrep), hrep)
        z = self.slate(f + hrep)
        return self.head(torch.cat([z, hrep], -1)).squeeze(-1)


def build(D, X, rows, seg_list):
    toks, pads = [], []
    s0 = 0
    for c, n in seg_list:
        tk, pd = history_tokens(D, rows[s0:s0 + n], c); toks.append(tk); pads.append(pd); s0 += n
    return (torch.from_numpy(X.reshape(-1, 10, X.shape[1])), torch.from_numpy(np.concatenate(toks)),
            torch.from_numpy(np.concatenate(pads)))


def predict(m, tens, bs=2048):
    m.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(tens[0]), bs):
            out.append(torch.sigmoid(m(*[t[s:s + bs] for t in tens])).numpy())
    return np.concatenate(out).ravel()


def train(tr, ytr, va=None, yva=None, bs=512):
    m = HistNet(tr[0].shape[2])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    n = len(tr[0]); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=EPOCHS * ((n + bs - 1) // bs), pct_start=0.1)
    yt = torch.from_numpy(ytr.reshape(-1, 10).astype(F32)); lossf = nn.BCEWithLogitsLoss(); preds = []
    for ep in range(EPOCHS):
        m.train(); t0 = time.time(); perm = torch.randperm(n); tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]; loss = lossf(m(*[t[idx] for t in tr]), yt[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        msg = f"epoch {ep+1}/{EPOCHS} loss {tot/n:.5f} ({time.time()-t0:.0f}s)"
        if va is not None:
            p = predict(m, va); preds.append(p); msg += f"  val AUC {roc_auc_score(yva, p):.5f}"
        print(msg, flush=True)
    return m, preds


if __name__ == "__main__":
    if MODE == "val":
        Xtr, st = prep(np.load(f"data/{PRE}Xtr.npy")); ytr = np.load(f"data/{PRE}ytr.npy"); Rtr = np.load(f"data/{PRE}Rtr.npy")
        Xva, _ = prep(np.load(f"data/{PRE}Xva.npy"), st); yva = np.load(f"data/{PRE}yva.npy"); Rva = np.load(f"data/{PRE}Rva.npy")
        seg, end = segments(True, len(ytr))
        tr = build(P.T, Xtr, Rtr, seg); del Xtr
        va = build(P.T, Xva, Rva, [(end, len(yva))]); del Xva
        print(f"tokens built: train {tuple(tr[1].shape)}, val {tuple(va[1].shape)}", flush=True)
        _, preds = train(tr, ytr, va, yva)
        np.save(f"data/{PRE}hn_va_seed{SEED}.npy", preds[-1])
    else:
        Xtr, st = prep(np.load("data/final_Xtr.npy")); ytr = np.load("data/final_ytr.npy"); Rtr = np.load("data/final_Rtr.npy")
        Xev, _ = prep(np.load("data/final_Xev.npy"), st); Rev = np.load("data/final_Rev.npy")
        seg, _ = segments(False, len(ytr))
        tr = build(P.T, Xtr, Rtr, seg); del Xtr
        ev = build(P.E, Xev, Rev, [(P.CUT, len(Rev))]); del Xev
        m, _ = train(tr, ytr)
        np.save(f"data/hn_ev_seed{SEED}.npy", predict(m, ev)); print(f"saved data/hn_ev_seed{SEED}.npy")
