#!/usr/bin/env python3
"""SlateNet: transformer over the user's click history + transformer across the 10 candidates of a slate.

Per candidate it sees the engineered features (same as LightGBM, as-of-cutoff, leak-free) plus a learned
item embedding; the history encoder turns the user's last 20 clicks (+ time gaps) into a user token, and the
slate encoder lets candidates attend to each other and to the user. Trained with per-row BCE (global AUC).

  python slatenet.py val     # train on cached train cutoffs, report val AUC and blend with LightGBM
  python slatenet.py final   # train on final cache, write data/nn_ev.npy predictions for evaluation rows
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(int(__import__("os").environ.get("N_THREADS", min(14, __import__("os").cpu_count() or 1))))
torch.manual_seed(int(__import__("os").environ.get("SEED", 0)))
HL = 20
PRE = __import__("os").environ.get("CACHE_PRE", "")
MODE = sys.argv[1] if len(sys.argv) > 1 else "val"
EPOCHS = int(__import__("os").environ.get("EPOCHS", 8))

meta = np.load("data/meta.npz"); NI = int(meta["n_items"])
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))


def padded(D):
    off = D["h_off"]; n = len(D["e_ts"])
    H = np.full((n, HL), NI, np.int64); G = np.zeros((n, HL), np.float32)
    ln = np.diff(off)
    for j in range(HL):
        has = ln > j
        src = off[1:][has] - 1 - j
        H[has, HL - 1 - j] = D["h_item"][src]
        G[has, HL - 1 - j] = np.log1p((D["e_ts"][has] - D["h_ts"][src]) / 3600)
    return H, G


def prep(X, stats=None):
    X = np.sign(X) * np.log1p(np.abs(X))
    if stats is None:
        stats = (X.mean(0), X.std(0) + 1e-6)
    X = np.clip((X - stats[0]) / stats[1], -5, 5).astype(np.float32)
    return X, stats


def event_tensors(D, R, X):
    ev = D["r_ev"][R].reshape(-1, 10)
    assert (ev == ev[:, :1]).all(), "rows are not grouped by event"
    H, G = padded(D)
    e = ev[:, 0]
    return (torch.from_numpy(X.reshape(-1, 10, X.shape[1])), torch.from_numpy(D["r_item"][R].reshape(-1, 10).astype(np.int64)),
            torch.from_numpy(H[e]), torch.from_numpy(G[e]))


class SlateNet(nn.Module):
    def __init__(self, nf, d=int(__import__("os").environ.get("D", 64)), use_items=False):
        super().__init__()
        self.use_items = use_items
        self.item = nn.Embedding(NI + 1, d, padding_idx=NI)
        nn.init.normal_(self.item.weight, std=0.05)
        self.gap = nn.Linear(1, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        lay = lambda: nn.TransformerEncoderLayer(d, 4, 4 * d, 0.1, batch_first=True, norm_first=True)
        self.hist_enc = nn.TransformerEncoder(lay(), 2)
        self.feat = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, d))
        self.slate_enc = nn.TransformerEncoder(lay(), 2)
        self.head = nn.Sequential(nn.Linear(2 * d + 1, 64), nn.GELU(), nn.Linear(64, 1))
        self.head2 = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, cand, hist, gap):
        B = x.shape[0]
        if not self.use_items:  # features-only: no per-item parameters to memorise
            tok = self.feat(x)
            z = self.slate_enc(tok)
            return self.head2(torch.cat([z, tok], -1)).squeeze(-1)
        h = self.item(hist) + self.gap(gap[..., None])
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
        mask = torch.cat([torch.zeros(B, 1, dtype=torch.bool), hist == NI], 1)
        u = self.hist_enc(h, src_key_padding_mask=mask)[:, 0]               # user token
        ce = self.item(cand)
        tok = self.feat(x) + ce
        z = self.slate_enc(torch.cat([u[:, None], tok], 1))[:, 1:]           # candidates attend to each other
        dot = (u[:, None] * ce).sum(-1, keepdim=True)
        return self.head(torch.cat([z, ce * u[:, None], dot], -1)).squeeze(-1)


def predict(model, tens, bs=2048):
    model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(tens[0]), bs):
            out.append(torch.sigmoid(model(*[t[s:s + bs] for t in tens])).numpy())
    return np.concatenate(out).ravel()


def train(tr, ytr, va=None, yva=None, epochs=EPOCHS, bs=512):
    model = SlateNet(tr[0].shape[2])
    emb = [model.item.weight]; rest = [p for n, p in model.named_parameters() if n != "item.weight"]
    JRC = float(__import__("os").environ.get("JRC", 0))   # weight of the 11-way slate softmax (10 candidates + no-click)
    noclick = nn.Parameter(torch.tensor([2.0]))
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": 1e-4}, {"params": emb + [noclick], "weight_decay": 0.0}], lr=1e-3)
    n = len(tr[0]); steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()

    yt = torch.from_numpy(ytr.reshape(-1, 10).astype(np.float32))
    preds = []
    for ep in range(epochs):
        model.train(); t0 = time.time(); perm = torch.randperm(n); tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            logit = model(*[t[idx] for t in tr])
            loss = lossf(logit, yt[idx])
            if JRC > 0:
                yb = yt[idx]; full = torch.cat([logit, noclick.expand(len(idx), 1)], 1)
                target = torch.where(yb.sum(1) > 0, yb.argmax(1), torch.full((len(idx),), 10, dtype=torch.long))
                loss = loss + JRC * nn.functional.cross_entropy(full, target)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item() * len(idx)
        msg = f"epoch {ep+1}/{epochs} loss {tot/n:.5f} ({time.time()-t0:.0f}s)"
        if va is not None:
            p = predict(model, va); preds.append(p)
            msg += f"  val AUC {roc_auc_score(yva, p):.5f}"
        print(msg, flush=True)
    return model, preds


if __name__ == "__main__":
    if MODE == "val":
        Xtr, stats = prep(np.load(f"data/{PRE}Xtr.npy")); ytr = np.load(f"data/{PRE}ytr.npy")
        Xva, _ = prep(np.load(f"data/{PRE}Xva.npy"), stats); yva = np.load(f"data/{PRE}yva.npy")
        tr = event_tensors(T, np.load(f"data/{PRE}Rtr.npy"), Xtr); del Xtr
        va = event_tensors(T, np.load(f"data/{PRE}Rva.npy"), Xva); del Xva
        model, preds = train(tr, ytr, va, yva)
        p = preds[-1]  # last epoch (no selection on validation, so the score is honest)
        np.save(f"data/{PRE}nn_va_seed{__import__('os').environ.get('SEED', 0)}.npy", p)
        from scipy.stats import rankdata
        lg = np.load("data/pva.npy") if not PRE else np.load(f"data/{PRE}pva_lgb.npy")
        print(f"LightGBM {roc_auc_score(yva, lg):.5f} | SlateNet {roc_auc_score(yva, p):.5f}")
        for w in (0.3, 0.5, 0.7):
            print(f"  blend w_nn={w}: {roc_auc_score(yva, w * rankdata(p) + (1 - w) * rankdata(lg)):.5f}")
    else:
        Xtr, stats = prep(np.load("data/final_Xtr.npy")); ytr = np.load("data/final_ytr.npy")
        Xev, _ = prep(np.load("data/final_Xev.npy"), stats)
        tr = event_tensors(T, np.load("data/final_Rtr.npy"), Xtr); del Xtr
        ev = event_tensors(E, np.load("data/final_Rev.npy"), Xev); del Xev
        model, _ = train(tr, ytr)
        sd = __import__("os").environ.get("SEED", 0)
        np.save(f"data/nn_ev_seed{sd}.npy", predict(model, ev))
        print(f"saved data/nn_ev_seed{sd}.npy")
