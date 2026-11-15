"""GPU slate-softmax / transformer template, generalised from Phase 1 r5b_slatenet_expo.py (the R60 / J26 recipe).

Input: slates of K candidates (pad to K, mask the padding) with per-candidate features, optional item ids, and an
optional user history of item ids. Output: per-candidate logits. Losses:
  "mnl"  K+1-way softmax (K candidates + a no-click option): a choice model; predict() gives choice shares.
  "bce"  per-candidate sigmoid (optimises global AUC directly).
  "list" softmax over candidates only (ranking, one positive per slate).

    from toolkit.slatenet import SlateNet, fit, predict, device
    m = fit(dict(x=X, cand=C, hist=H, mask=M), y, val=(Va, yva), loss="mnl", epochs=6)
    p = predict(m, Te)                     # (n_slates, K) probabilities; wrap in an anytime Stage

Shapes: x (N,K,F) float, cand (N,K) int64 item ids or None, hist (N,L) int64 (pad = n_items) or None,
        mask (N,K) bool True = real candidate (None = all real). y (N,K) 0/1.

**Risk:** this has never run on a GPU (no GPU on our boxes or laptops). The CPU test in test_slatenet.py passes, and the
code is device-agnostic, but on site run `python toolkit/test_slatenet.py` on the H100 FIRST (≈30 s), and use
bf16 autocast only if that passes.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SlateNet(nn.Module):
    def __init__(self, n_feat, n_items=0, d=64, heads=4, layers=2, dropout=0.1, use_hist=True):
        super().__init__()
        self.n_items = n_items
        self.feat = nn.Sequential(nn.Linear(n_feat, 256), nn.GELU(), nn.Dropout(dropout), nn.Linear(256, d))
        lay = lambda: nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True)
        self.slate_enc = nn.TransformerEncoder(lay(), layers, enable_nested_tensor=False)
        self.item = nn.Embedding(n_items + 1, d, padding_idx=n_items) if n_items else None
        if self.item is not None:
            nn.init.normal_(self.item.weight, std=0.05)
        self.use_hist = use_hist and n_items > 0
        if self.use_hist:
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            self.hist_enc = nn.TransformerEncoder(lay(), layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(2 * d + 1, 64), nn.GELU(), nn.Linear(64, 1))
        self.nc = nn.Sequential(nn.Linear(2 * d, 64), nn.GELU(), nn.Linear(64, 1))  # no-click utility from the slate

    def forward(self, x, cand=None, hist=None, mask=None):
        B, K, _ = x.shape
        tok = self.feat(x.float())
        ce = self.item(cand) if (self.item is not None and cand is not None) else torch.zeros_like(tok)
        tok = tok + ce
        pad = None if mask is None else ~mask
        if self.use_hist and hist is not None:
            h = self.item(hist)
            h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
            hm = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), hist == self.n_items], 1)
            u = self.hist_enc(h, src_key_padding_mask=hm)[:, 0]
            seq = torch.cat([u[:, None], tok], 1)
            spad = None if pad is None else torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad], 1)
            z = self.slate_enc(seq, src_key_padding_mask=spad)[:, 1:]
            dot = (u[:, None] * ce).sum(-1, keepdim=True)
        else:
            z = self.slate_enc(tok, src_key_padding_mask=pad)
            dot = torch.zeros(B, K, 1, device=x.device)
        logit = self.head(torch.cat([z, tok, dot], -1)).squeeze(-1)
        if mask is not None:
            logit = logit.masked_fill(~mask, -1e4)
            m = mask.unsqueeze(-1).float()
            mean = (z * m).sum(1) / m.sum(1).clamp(min=1)
            mx = z.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
        else:
            mean, mx = z.mean(1), z.max(1).values
        return logit, self.nc(torch.cat([mean, mx], -1)).squeeze(-1)


def _loss(kind, logit, nc, y, mask):
    if kind == "bce":
        l = nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
        return (l * mask).sum() / mask.sum() if mask is not None else l.mean()
    if kind == "mnl":
        full = torch.cat([logit, nc[:, None]], 1)
        tgt = torch.where(y.sum(1) > 0, y.argmax(1), torch.full_like(y[:, 0], logit.shape[1], dtype=torch.long))
        return nn.functional.cross_entropy(full, tgt.long())
    if kind == "list":
        keep = y.sum(1) > 0
        return nn.functional.cross_entropy(logit[keep], y[keep].argmax(1)) if keep.any() else logit.sum() * 0
    raise ValueError(kind)


def _batches(D, idx, dev):
    return {k: (None if v is None else torch.as_tensor(v[idx]).to(dev, non_blocking=True)) for k, v in D.items()}


def _np_idx(D, idx):
    return {k: (None if v is None else v[idx]) for k, v in D.items()}


def fit(D, y, val=None, loss="mnl", epochs=6, bs=512, lr=1e-3, wd=1e-4, n_items=0, d=64, seed=0, amp=None,
        time_budget_s=None, val_metric=None, verbose=True):
    """Train. D: dict with x / cand / hist / mask (numpy). Keeps the best epoch on val if val is given.
    time_budget_s: stop training when exceeded (round time is scarce). amp: 'bf16' on GPU if the self-test passed."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device()
    D = {k: D.get(k) for k in ("x", "cand", "hist", "mask")}
    m = SlateNet(D["x"].shape[2], n_items=n_items, d=d, use_hist=D["hist"] is not None).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    n = len(D["x"])
    steps = epochs * math.ceil(n / bs)
    # OneCycle needs > ~1 warm-up step; very short runs (smoke tests, tiny data) use a constant LR
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=max(0.1, 2.0 / steps))
             if steps >= 20 else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0))
    yt = np.asarray(y, np.float32)
    t0 = time.monotonic()
    best, best_state = -np.inf, None
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            b = _batches(D, idx, dev)
            yb = torch.as_tensor(yt[idx], device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(amp == "bf16" and dev.type == "cuda")):
                logit, nc = m(**b)
            l = _loss(loss, logit.float(), nc.float(), yb, None if b["mask"] is None else b["mask"].float())
            opt.zero_grad(set_to_none=True)
            l.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += l.item() * len(idx)
        msg = f"epoch {ep + 1}/{epochs} loss {tot / n:.5f} ({time.monotonic() - t0:.0f}s, {dev.type})"
        if val is not None:
            p = predict((m, loss), val[0])
            score = val_metric(val[1], p) if val_metric else -_val_loss(val[1], p, val[0].get("mask"))
            msg += f" val {score:.5f}"
            if score > best:
                best, best_state = score, {k: v.detach().clone() for k, v in m.state_dict().items()}
        if verbose:
            print("[slatenet]", msg, file=sys.stderr, flush=True)
        if time_budget_s and time.monotonic() - t0 > time_budget_s:
            print("[slatenet] time budget reached; stopping", file=sys.stderr, flush=True)
            break
    if best_state is not None:
        m.load_state_dict(best_state)
    return (m, loss)


def _val_loss(y, p, mask):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    l = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(l[mask].mean() if mask is not None else l.mean())


@torch.no_grad()
def predict(model, D, bs=4096):
    """(N, K) probabilities: MNL / list -> choice shares; bce -> sigmoid. Padding gets 0."""
    m, kind = model
    m.eval()
    dev = next(m.parameters()).device
    D = {k: D.get(k) for k in ("x", "cand", "hist", "mask")}
    out = []
    for s in range(0, len(D["x"]), bs):
        b = _batches(D, np.arange(s, min(s + bs, len(D["x"]))), dev)
        logit, nc = m(**b)
        logit, nc = logit.float(), nc.float()
        if kind == "mnl":
            p = torch.softmax(torch.cat([logit, nc[:, None]], 1), 1)[:, :-1]
        elif kind == "list":
            p = torch.softmax(logit, 1)
        else:
            p = torch.sigmoid(logit)
        if b["mask"] is not None:
            p = p * b["mask"]
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def save(model, path):
    m, kind = model
    torch.save({"state": m.state_dict(), "kind": kind, "cfg": dict(n_feat=m.feat[0].in_features, n_items=m.n_items,
                d=m.feat[-1].out_features, use_hist=m.use_hist)}, path)


def load(path):
    ck = torch.load(path, map_location=device())
    m = SlateNet(**ck["cfg"]).to(device())
    m.load_state_dict(ck["state"])
    return (m, ck["kind"])
