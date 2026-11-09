#!/usr/bin/env python3
"""box4 R74: DIN-style HISTORY-ATTENTION member (Marsellus 17:57). Learned item-id embeddings (dim DE = 8 R25 dims + extra),
per-candidate attention over the event's own history (<= 20 items, the data's cap), MNL over the slate + no-click.
  item emb   E[i] = [R25 _r25gb1 at day-1 cutoff (8-d, x INIT_S; built < c1, so no training-label leak into the init) | N(0, .05)
             extra dims]; padding / unseen items = a shared learned OOV row (index NI)
  history    tokens k_j = E[h_j] + W_gap * log1p(hours since h_j), last 20 history items of the event (own history, before it)
  attention  DIN: a_cj = MLP([q, k, q*k, q-k]) with q = E[cand]; masked softmax over the history -> pooled p_c; also sum-cos
  row        tok = MLP(cache cols, prep = r5b_slatenet_expo's signed-log1p standardise clip 5); u_c = head([tok, q, p, q*p, q.p])
  slate      11-way softmax [u_1..u_10, u_0], u_0 = no-click MLP(mean / max tok, mean p); cross-entropy on the clicked slot / no-click
Training: AdamW + OneCycle (house recipe), EPOCHS fixed, last epoch scored (no selection on val; val AUC printed per epoch for
information only). Outputs {DIR}/{PRE}box4_r74_va_seed{S}.npy (val; 11-way probs of the 10 candidates, cache row order) or
{DIR}/box4_r74_ev_seed{S}.npy (final).
  MODE=val DIR=box/work/k24 SEED=1 EPOCHS=4 NT=48 python box/box4_r74_din.py
"""
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

MODE = os.environ.get("MODE", "val"); DIR = os.environ.get("DIR", "box/work/k24"); SEED = int(os.environ.get("SEED", 1))
EPOCHS = int(os.environ.get("EPOCHS", 4)); NT = int(os.environ.get("NT", 48)); BS = int(os.environ.get("BS", 512))
DE = int(os.environ.get("DE", 24)); D = int(os.environ.get("D", 64)); INIT_S = float(os.environ.get("INIT_S", 1.0))
WD_EMB = float(os.environ.get("WD_EMB", 1e-5)); LR = float(os.environ.get("LR", 1e-3)); DR = float(os.environ.get("DROP", 0.1))
INIT_CUT = int(os.environ.get("INIT_CUT", 1737417600)); VD = os.environ.get("VD", "box/work/k24r25")
FREEZE = int(os.environ.get("FREEZE", 0)); EMB_LRM = float(os.environ.get("EMB_LRM", 1.0)); ID_DROP = float(os.environ.get("ID_DROP", 0))
ID_OFF = int(os.environ.get("ID_OFF", 0)); BLOCKV = int(os.environ.get("BLOCKV", 0))   # frozen R25 at each row block's OWN cutoff (val/test: C4 / C7)   # control: every id -> the OOV row (no id / history path information)
torch.set_num_threads(NT); torch.manual_seed(SEED); np.random.seed(SEED)
t00 = time.time(); log = lambda *a: print(f"[{time.time() - t00:6.0f}s]", *a, flush=True)
HL, NI = 20, 50000; T0_ = 1737331200
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))


def padded(Dd):  # = r5b_slatenet_expo.padded: last HL history items (oldest first, NI = pad) and log1p hours since each
    off = Dd["h_off"]; n = len(Dd["e_ts"]); H = np.full((n, HL), NI, np.int64); G = np.zeros((n, HL), np.float32); ln = np.diff(off)
    for j in range(HL):
        has = ln > j; src = off[1:][has] - 1 - j
        H[has, HL - 1 - j] = Dd["h_item"][src]; G[has, HL - 1 - j] = np.log1p((Dd["e_ts"][has] - Dd["h_ts"][src]) / 3600)
    return H, G


def prep(X, stats=None, chunk=400_000):  # = r5b_slatenet_expo.prep
    tf = lambda b: np.sign(b) * np.log1p(np.abs(np.asarray(b, np.float32)))
    if stats is None:
        n = len(X); m = sum(tf(X[i:i + chunk]).sum(0, dtype=np.float64) for i in range(0, n, chunk)) / n
        v = sum(((tf(X[i:i + chunk]) - m) ** 2).sum(0) for i in range(0, n, chunk)) / n
        stats = (m.astype(np.float32), (np.sqrt(v) + 1e-6).astype(np.float32))
    out = np.empty(X.shape, np.float16)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = np.nan_to_num(np.clip((tf(X[i:i + chunk]) - stats[0]) / stats[1], -5, 5))
    return out, stats


def tensors(Dd, R, X, y=None, blkev=None):
    ev = Dd["r_ev"][R].reshape(-1, 10); assert (ev == ev[:, :1]).all(), "rows not grouped by event"
    H, G = padded(Dd); e = ev[:, 0]; H, G = H[e], G[e]
    if ID_OFF:
        H = np.full_like(H, NI)
    ci = np.full(len(R), NI, np.int64) if ID_OFF else Dd["r_item"][R].astype(np.int64)
    if BLOCKV:  # per-event block id -> offset the ids into a stacked table of per-cutoff R25 vectors (block b uses rows b*(NI+1)..)
        blk = np.asarray(blkev); assert len(blk) == len(e) and blk.min() >= 1 and blk.max() <= 7
        bo = (blk - 1).astype(np.int64) * (NI + 1); ci = ci + np.repeat(bo, 10); H = np.where(H == NI, NI, H) + bo[:, None]
    out = [torch.from_numpy(X.reshape(-1, 10, X.shape[1])), torch.from_numpy(ci.reshape(-1, 10)),
           torch.from_numpy(H), torch.from_numpy(G)]
    return out, (None if y is None else torch.from_numpy(y.reshape(-1, 10).astype(np.float32)))


class DIN(nn.Module):
    def __init__(self, nf):
        super().__init__()
        W = np.zeros((NI + 1, DE), np.float32); W[:, 8:] = np.random.default_rng(SEED).normal(0, 0.05, (NI + 1, DE - 8))
        V = np.load(f"{VD}/sphfit_c{INIT_CUT}_k24_r25gb1.npy").astype(np.float32); assert V.shape == (NI, 8)
        V = V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9); W[:NI, :8] = INIT_S * V
        if BLOCKV:
            Ws = []
            for d in range(1, 8):
                f = f"{VD}/sphfit_c{T0_ + d * 86400}_k24_r25gb1.npy"; Wd = np.zeros((NI + 1, DE), np.float32)
                if os.path.exists(f):
                    Vd = np.load(f).astype(np.float32); Wd[:NI, :8] = INIT_S * Vd / (np.linalg.norm(Vd, axis=1, keepdims=True) + 1e-9)
                Ws.append(Wd)
            W = np.concatenate(Ws)
        self.emb = nn.Embedding(len(W), DE); self.emb.weight.data = torch.from_numpy(W)
        self.gap = nn.Linear(1, DE)
        self.att = nn.Sequential(nn.Linear(4 * DE, 32), nn.GELU(), nn.Linear(32, 1))
        self.feat = nn.Sequential(nn.Linear(nf, 256), nn.GELU(), nn.Dropout(DR), nn.Linear(256, D), nn.GELU())
        self.head = nn.Sequential(nn.Linear(D + 3 * DE + 2, 128), nn.GELU(), nn.Dropout(DR), nn.Linear(128, 1))
        self.nc = nn.Sequential(nn.Linear(2 * D + DE, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x, cand, hist, gap):
        tok = self.feat(x.float())                                              # (B, 10, D)
        q = self.emb(cand)                                                      # (B, 10, DE)
        k = self.emb(hist) + self.gap(gap[..., None])                           # (B, HL, DE)
        pad = (hist % (NI + 1)) == NI                                           # (B, HL)
        qe = q[:, :, None, :].expand(-1, -1, HL, -1); ke = k[:, None].expand(-1, 10, -1, -1)
        a = self.att(torch.cat([qe, ke, qe * ke, qe - ke], -1)).squeeze(-1)    # (B, 10, HL)
        a = a.masked_fill(pad[:, None, :], -1e4); w = torch.softmax(a, -1) * (~pad).float()[:, None, :]
        p = (w[..., None] * ke).sum(2)                                          # (B, 10, DE)
        cs = torch.nn.functional.normalize(q, dim=-1); ks = torch.nn.functional.normalize(self.emb(hist), dim=-1)
        sc = (torch.einsum("bcd,bhd->bch", cs, ks) * (~pad).float()[:, None, :]).sum(-1, keepdim=True) / (1 + (~pad).sum(1)[:, None, None])
        u = self.head(torch.cat([tok, q, p, q * p, (q * p).sum(-1, keepdim=True), sc], -1)).squeeze(-1)
        u0 = self.nc(torch.cat([tok.mean(1), tok.max(1).values, p.mean(1)], -1))
        return torch.cat([u, u0], 1)


def predict(m, tens, bs=2048):
    m.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(tens[0]), bs):
            out.append(torch.softmax(m(*[t[s:s + bs] for t in tens]), 1)[:, :10].numpy())
    return np.concatenate(out).ravel()


def cache_blocks(Dd, R):  # per-EVENT block index of a training cache (blocks = points where the row event time drops)
    ets = Dd["e_ts"][Dd["r_ev"][R]]; b = np.zeros(len(R), int)
    for k, st in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
        b[st:] = k + 1
    assert (ets >= T0_ + b * 86400).all(), "row before its block cutoff"
    return b.reshape(-1, 10)[:, 0]


def train(tr, yt, va=None, yva=None):
    m = DIN(tr[0].shape[2]); emb = [m.emb.weight]; rest = [p for n_, p in m.named_parameters() if n_ != "emb.weight"]
    if FREEZE:
        m.emb.weight.requires_grad_(False)
    groups = [{"params": rest, "weight_decay": 1e-4}] + ([] if FREEZE else [{"params": emb, "weight_decay": WD_EMB}])
    opt = torch.optim.AdamW(groups, lr=LR)
    n = len(tr[0]); steps = EPOCHS * ((n + BS - 1) // BS)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR] + ([] if FREEZE else [LR * EMB_LRM]), total_steps=steps, pct_start=0.1)
    tgt = torch.where(yt.sum(1) > 0, yt.argmax(1), torch.full((n,), 10, dtype=torch.long))
    for ep in range(EPOCHS):
        m.train(); t0 = time.time(); perm = torch.randperm(n); tot = 0.0
        for s in range(0, n, BS):
            idx = perm[s:s + BS]; bt = [t[idx] for t in tr]
            if ID_DROP > 0:
                bt[1] = bt[1].masked_fill(torch.rand(bt[1].shape) < ID_DROP, NI); bt[2] = bt[2].masked_fill(torch.rand(bt[2].shape) < ID_DROP, NI)
            z = m(*bt); loss = nn.functional.cross_entropy(z, tgt[idx])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step()
            tot += loss.item() * len(idx)
        msg = f"epoch {ep + 1}/{EPOCHS} loss {tot / n:.5f} ({time.time() - t0:.0f}s)"
        if va is not None:
            p = predict(m, va); msg += f"  val AUC {roc_auc_score(yva, p):.5f}"
        log(msg)
    return m


if MODE == "val":
    Xtr, st = prep(np.load(f"{DIR}/v_Xtr.npy", mmap_mode="r")); ytr = np.load(f"{DIR}/v_ytr.npy")
    Xva, _ = prep(np.load(f"{DIR}/v_Xva.npy", mmap_mode="r"), st); yva = np.load(f"{DIR}/v_yva.npy")
    Rtr_ = np.load(f"{DIR}/v_Rtr.npy").astype(np.int64); Rva_ = np.load(f"{DIR}/v_Rva.npy").astype(np.int64)
    tr, yt = tensors(T, Rtr_, Xtr, ytr, cache_blocks(T, Rtr_)); del Xtr
    va, _ = tensors(T, Rva_, Xva, None, np.full(len(Rva_) // 10, 4)); del Xva
    log(f"val: train events {len(tr[0]):,}, val events {len(va[0]):,}, cols {tr[0].shape[2]}, DE {DE} D {D} init c{INIT_CUT} x{INIT_S}")
    m = train(tr, yt, va, yva); p = predict(m, va)
    np.save(f"{DIR}/v_box4_r74{os.environ.get('TAG', '')}_va_seed{SEED}.npy", p.astype(np.float32))
    log(f"R74 val seed {SEED}: AUC {roc_auc_score(yva, p):.5f} (last epoch) -> {DIR}/v_box4_r74_va_seed{SEED}.npy")
else:
    meta = open(f"{DIR}/final_meta.txt").read() if os.path.exists(f"{DIR}/final_meta.txt") else ""
    assert meta.startswith("K_SVD=24\n"), f"Q31 guard: {DIR}/final_* is not the K24 cache"
    Xtr, st = prep(np.load(f"{DIR}/final_Xtr.npy", mmap_mode="r")); ytr = np.load(f"{DIR}/final_ytr.npy")
    Xev, _ = prep(np.load(f"{DIR}/final_Xev.npy", mmap_mode="r"), st)
    Rtr_ = np.load(f"{DIR}/final_Rtr.npy").astype(np.int64); Rev_ = np.load(f"{DIR}/final_Rev.npy").astype(np.int64)
    tr, yt = tensors(T, Rtr_, Xtr, ytr, cache_blocks(T, Rtr_)); del Xtr
    ev, _ = tensors(E, Rev_, Xev, None, np.full(len(Rev_) // 10, 7)); del Xev
    log(f"final: train events {len(tr[0]):,}, eval events {len(ev[0]):,}")
    m = train(tr, yt); p = predict(m, ev); assert np.isfinite(p).all()
    np.save(f"{DIR}/box4_r74_ev_seed{SEED}.npy", p.astype(np.float32)); log(f"R74 final seed {SEED} saved, mean p {p.mean():.4f}")
