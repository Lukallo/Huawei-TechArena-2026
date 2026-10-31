#!/usr/bin/env python3
"""Round-6 (Track A) copy of r5b_slatenet_expo.py with the cache and exposure-file paths as env:
  EXPO=r5b_expo   exposure files data/{EXPO}_spec_tr / _spec_va (val) and _final_tr / _final_ev (final)
  FINAL_DIR=data  dir holding the final_* cache (final_meta.txt must say K_SVD=FINAL_K); output still data/{TAG}_ev_seed*.npy
Defaults reproduce r5b_slatenet_expo.py. Original docstring:
Q11 copy of slatenet.py: MNL SlateNet plus a SHARE-ONLY exposure branch g = MLP(exposure features), added to the
10 candidate logits and never to the no-click logit. Exposure features: data/r5b_expo_*.npy (r5b_expo_dump.py).
Feature caches are held as float16 to stay under 5 GB.
  LOSS=mnl SEED=0 TAG=mnlx_tsf_k24 CACHE_PRE=pt2tsn24_ DATA_DIR=data/spec python r5b_slatenet_expo.py val
  LOSS=mnl SEED=0 TAG=mnlx_tsf_k24 DATA_DIR=data python r5b_slatenet_expo.py final

Original: SlateNet: transformer over the user's click history + transformer across the 10 candidates of a slate.

Per candidate it sees the engineered features (same as LightGBM, as-of-cutoff, leak-free) plus a learned
item embedding; the history encoder turns the user's last 20 clicks (+ time gaps) into a user token, and the
slate encoder lets candidates attend to each other and to the user. Trained with per-row BCE (global AUC).

  python slatenet.py val     # train on cached train cutoffs, report val AUC and blend with LightGBM
  python slatenet.py final   # train on final cache, write $DATA_DIR/nn_ev_seed{SEED}.npy for evaluation rows
  LOSS=mnl python slatenet.py val|final  # pure 11-way choice model: 10 candidates + an event-level no-click utility,
                                         # predictions are softmax shares; outputs are named mnl_* (TAG overrides)

Reads the caches pipeline.py writes with CACHE_X=1 (same DATA_DIR and CACHE_PRE).
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

torch.set_num_threads(int(os.environ.get("N_THREADS", min(14, os.cpu_count() or 1))))
SEED = os.environ.get("SEED", "0")
torch.manual_seed(int(SEED))
HL = 20
DATA = os.environ.get("DATA_DIR", "data")
PRE = os.environ.get("CACHE_PRE", "")
MODE = sys.argv[1] if len(sys.argv) > 1 else "val"
EPOCHS = int(os.environ.get("EPOCHS", 8))
MNL = os.environ.get("LOSS", "bce") == "mnl"  # pure 11-way choice model: softmax over 10 candidates + no-click
TAG = os.environ.get("TAG", "mnl" if MNL else "nn")
EXPO = os.environ.get("EXPO", "r5b_expo"); FD = os.environ.get("FINAL_DIR", "data")  # output name: {PRE}{TAG}_va_seed*.npy / {TAG}_ev_seed*.npy

meta = np.load(f"{DATA}/meta.npz"); NI = int(meta["n_items"])
T = dict(np.load(f"{DATA}/train.npz")); E = dict(np.load(f"{DATA}/eval.npz"))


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


def prep(X, stats=None, chunk=400_000):
    # in place, by row chunks: the final cache (6.6M x 141) can't afford full-size temporaries
    tf = lambda b: np.sign(b) * np.log1p(np.abs(np.asarray(b, np.float32)))
    if stats is None:
        n = len(X); m = sum(tf(X[i:i + chunk]).sum(0, dtype=np.float64) for i in range(0, n, chunk)) / n
        v = sum(((tf(X[i:i + chunk]) - m) ** 2).sum(0) for i in range(0, n, chunk)) / n
        stats = (m.astype(np.float32), (np.sqrt(v) + 1e-6).astype(np.float32))
    out = np.empty(X.shape, np.float16)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = np.clip((tf(X[i:i + chunk]) - stats[0]) / stats[1], -5, 5)
    return out, stats


def event_tensors(D, R, X, XE):
    ev = D["r_ev"][R].reshape(-1, 10)
    assert (ev == ev[:, :1]).all(), "rows are not grouped by event"
    H, G = padded(D)
    e = ev[:, 0]
    return (torch.from_numpy(X.reshape(-1, 10, X.shape[1])), torch.from_numpy(D["r_item"][R].reshape(-1, 10).astype(np.int64)),
            torch.from_numpy(H[e]), torch.from_numpy(G[e]), torch.from_numpy(XE.reshape(-1, 10, XE.shape[1])))


class SlateNet(nn.Module):
    def __init__(self, nf, nfe, d=int(os.environ.get("D", 64)), use_items=False):
        super().__init__()
        self.expo = nn.Sequential(nn.Linear(nfe, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))
        self.use_items = use_items
        self.item = nn.Embedding(NI + 1, d, padding_idx=NI)
        nn.init.normal_(self.item.weight, std=0.05)
        self.gap = nn.Linear(1, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        dr = float(os.environ.get("DROP", 0.1))
        lay = lambda: nn.TransformerEncoderLayer(d, 4, 4 * d, dr, batch_first=True, norm_first=True)
        self.hist_enc = nn.TransformerEncoder(lay(), 2)
        self.feat = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Dropout(dr), nn.Linear(256, d))
        self.slate_enc = nn.TransformerEncoder(lay(), 2)
        self.head = nn.Sequential(nn.Linear(2 * d + 1, 64), nn.GELU(), nn.Linear(64, 1))
        self.head2 = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))
        self.nc = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))  # event-level no-click utility

    def forward(self, x, cand, hist, gap, xe):
        B = x.shape[0]; x = x.float(); xe = xe.float()
        if not self.use_items:  # features-only: no per-item parameters to memorise
            tok = self.feat(x)
            z = self.slate_enc(tok)
            out = self.head2(torch.cat([z, tok], -1)).squeeze(-1) + self.expo(xe).squeeze(-1)  # share-only exposure
            if MNL:  # 11th column: the no-click option, from the pooled slate
                out = torch.cat([out, self.nc(torch.cat([z.mean(1), z.max(1).values], -1))], 1)
            return out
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
            z = model(*[t[s:s + bs] for t in tens])
            out.append((torch.softmax(z, 1)[:, :10] if MNL else torch.sigmoid(z)).numpy())
    return np.concatenate(out).ravel()


def train(tr, ytr, va=None, yva=None, epochs=EPOCHS, bs=512):
    model = SlateNet(tr[0].shape[2], tr[4].shape[2])
    emb = [model.item.weight]; rest = [p for n, p in model.named_parameters() if n != "item.weight"]
    JRC = float(os.environ.get("JRC", 0))   # weight of the 11-way slate softmax (10 candidates + no-click)
    noclick = nn.Parameter(torch.tensor([2.0]))
    # regularisation switches (defaults = the original recipe): WD / WD_EMB weight decay on the network / the free item
    # embeddings, EMA weight averaging (decay per step; the averaged model is what's scored), NOISE Gaussian input noise
    wd, wd_emb = float(os.environ.get("WD", 1e-4)), float(os.environ.get("WD_EMB", 0.0))
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": wd}, {"params": emb, "weight_decay": wd_emb},
                             {"params": [noclick], "weight_decay": 0.0}], lr=1e-3)
    ema_d, noise = float(os.environ.get("EMA", 0)), float(os.environ.get("NOISE", 0))
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(ema_d)) if ema_d > 0 else None
    n = len(tr[0]); steps = epochs * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()

    yt = torch.from_numpy(ytr.reshape(-1, 10).astype(np.float32))
    preds = []
    for ep in range(epochs):
        model.train(); t0 = time.time(); perm = torch.randperm(n); tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            bt = [t[idx] for t in tr]
            if noise > 0:
                bt[0] = bt[0].float() + noise * torch.randn_like(bt[0].float())
            logit = model(*bt)
            if MNL:
                yb = yt[idx]
                target = torch.where(yb.sum(1) > 0, yb.argmax(1), torch.full((len(idx),), 10, dtype=torch.long))
                loss = nn.functional.cross_entropy(logit, target)
            else:
                loss = lossf(logit, yt[idx])
            if JRC > 0 and not MNL:
                yb = yt[idx]; full = torch.cat([logit, noclick.expand(len(idx), 1)], 1)
                target = torch.where(yb.sum(1) > 0, yb.argmax(1), torch.full((len(idx),), 10, dtype=torch.long))
                loss = loss + JRC * nn.functional.cross_entropy(full, target)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item() * len(idx)
            if ema is not None:
                ema.update_parameters(model)
        msg = f"epoch {ep+1}/{epochs} loss {tot/n:.5f} ({time.time()-t0:.0f}s)"
        if va is not None:
            p = predict(model if ema is None else ema.module, va); preds.append(p)
            msg += f"  val AUC {roc_auc_score(yva, p):.5f}"
        print(msg, flush=True)
    return (model if ema is None else ema.module), preds


if __name__ == "__main__":
    if MODE == "val":
        Xtr, stats = prep(np.load(f"{DATA}/{PRE}Xtr.npy", mmap_mode="r")); ytr = np.load(f"{DATA}/{PRE}ytr.npy")
        Etr, es = prep(np.load(f"data/{EXPO}_spec_tr.npy")); Eva, _ = prep(np.load(f"data/{EXPO}_spec_va.npy"), es)
        Xva, _ = prep(np.load(f"{DATA}/{PRE}Xva.npy"), stats); yva = np.load(f"{DATA}/{PRE}yva.npy")
        tr = event_tensors(T, np.load(f"{DATA}/{PRE}Rtr.npy"), Xtr, Etr); del Xtr
        va = event_tensors(T, np.load(f"{DATA}/{PRE}Rva.npy"), Xva, Eva); del Xva
        model, preds = train(tr, ytr, va, yva)
        p = preds[-1]  # last epoch (no selection on validation, so the score is honest)
        np.save(f"{DATA}/{PRE}{TAG}_va_seed{SEED}.npy", p)
        from scipy.stats import rankdata
        # pipeline.py val writes {PRE}pva_lgb.npy; pva.npy is the name used by caches from before that
        lg_path = f"{DATA}/{PRE}pva_lgb.npy"
        if not os.path.exists(lg_path) and os.path.exists(f"{DATA}/pva.npy"):
            lg_path = f"{DATA}/pva.npy"
        lg = np.load(lg_path)
        print(f"LightGBM {roc_auc_score(yva, lg):.5f} | SlateNet {roc_auc_score(yva, p):.5f}")
        for w in (0.3, 0.5, 0.7):
            print(f"  blend w_nn={w}: {roc_auc_score(yva, w * rankdata(p) + (1 - w) * rankdata(lg)):.5f}")
    else:
        # Q31 guard: the shared final cache is rebuilt per K; this net's val side is the tsn K24 cache
        KF = os.environ.get("FINAL_K", "24")
        meta = open(f"{FD}/final_meta.txt").read() if os.path.exists(f"{FD}/final_meta.txt") else ""
        assert meta.startswith(f"K_SVD={KF}\n"), f"Q31 guard: {FD}/final_* is not the K{KF} cache ({meta[:12]!r})"
        assert (E["r_rowid"][np.load(f"{FD}/final_Rev.npy")] == E["r_rowid"][np.load("data/final_Rev.npy")]).all()
        Xtr, stats = prep(np.load(f"{FD}/final_Xtr.npy", mmap_mode="r")); ytr = np.load(f"{FD}/final_ytr.npy")
        Etr, es = prep(np.load(f"data/{EXPO}_final_tr.npy")); Eev, _ = prep(np.load(f"data/{EXPO}_final_ev.npy"), es)
        assert len(Etr) == len(Xtr) and len(Eev) == len(Xev := np.load(f"{FD}/final_Xev.npy", mmap_mode="r"))
        Xev, _ = prep(Xev, stats)
        tr = event_tensors(T, np.load(f"{FD}/final_Rtr.npy"), Xtr, Etr); del Xtr
        ev = event_tensors(E, np.load(f"{FD}/final_Rev.npy"), Xev, Eev); del Xev
        model, _ = train(tr, ytr)
        np.save(f"{DATA}/{TAG}_ev_seed{SEED}.npy", predict(model, ev))
        print(f"saved {DATA}/{TAG}_ev_seed{SEED}.npy")
