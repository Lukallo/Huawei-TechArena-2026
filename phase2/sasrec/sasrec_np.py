"""Torch-free SASRec inference (numpy only) + the history -> token helpers shared with sasrec.py.

A model trained with sasrec.fit() is exported once with `sasrec.export_numpy(m, "sasrec_np.npz")` (on any device).
A fresh process then scores with numpy only (no torch import, ~0.1 s cold start instead of 1-3 s):

    import sasrec_np as SN
    m = SN.load("sasrec_np.npz")
    p = SN.score(m, histories, cand)            # same as sasrec.score() to ~1e-5
    top = SN.candidates(m, histories, k=50)

Histories follow phase2/INTERFACE.md: list of (item_id, timestamp, response) per user.
Response codes: 1 = click / play, 0 = shown-not-chosen / skip, 2 = replay, 3 = shown (no interaction).
A v1 model (typed=False) uses only response 1 (and 2) entries; a typed model (v2) feeds every entry with its event
type. Within one timestamp, clicks come first (the training order).
"""
from __future__ import annotations

import json
import math

import numpy as np

N_GAP = 20          # gap buckets: 0 pad, 1 BOS, 2 first token, 3.. log2(1 + minutes since previous token)
N_TYPE = 5          # event types: 0 BOS/pad, 1 play, 2 skip, 3 replay, 4 shown
RESP2TYPE = {1: 1, 0: 2, 2: 3, 3: 4}
CLICK_TYPES = (1, 3)


def _gap_bucket(ts):
    """ts: (n,) timestamps (seconds) in order -> (n,) gap buckets (first = 2)."""
    ts = np.asarray(ts, np.int64)
    out = np.full(len(ts), 2, np.int64)
    if len(ts) > 1:
        g = np.maximum(np.diff(ts), 0) / 60.0
        out[1:] = 3 + np.minimum(np.floor(np.log2(1.0 + g)), N_GAP - 4).astype(np.int64)
    return out


def histories_to_tokens(histories, n_items, maxlen, typed=False):
    """INTERFACE histories -> (tok, gap, pos, typ) numpy arrays (n, maxlen + 1) / (n,).
    typed=False: only click entries (response 1 or 2) are used, all as type 1 (v1 behaviour).
    typed=True: every entry, type from RESP2TYPE (unknown response codes are dropped).
    Item id -1 or >= n_items = OOV token. The last `maxlen` tokens are kept."""
    L = maxlen + 1
    n = len(histories)
    tok = np.zeros((n, L), np.int64); gap = np.zeros((n, L), np.int64); pos = np.zeros(n, np.int64)
    typ = np.zeros((n, L), np.int64)
    tok[:, 0], gap[:, 0] = n_items + 1, 1
    for r, h in enumerate(histories):
        if not h:
            continue
        a = np.asarray(h, np.int64).reshape(-1, 3)
        if typed:
            t = np.array([RESP2TYPE.get(int(x), -1) for x in a[:, 2]], np.int64)
            keep = t > 0
            a, t = a[keep], t[keep]
        else:
            keep = (a[:, 2] == 1) | (a[:, 2] == 2)
            a = a[keep]
            t = np.ones(len(a), np.int64)
        if not len(a):
            continue
        clk = np.isin(t, CLICK_TYPES)
        o = np.lexsort((~clk, a[:, 1]))                   # by time, clicks first within a timestamp
        a, t = a[o][-maxlen:], t[o][-maxlen:]
        g = _gap_bucket(a[:, 1])
        it = a[:, 0]
        it = np.where((it >= 0) & (it < n_items), it + 1, n_items + 2)
        tok[r, 1:1 + len(it)] = it
        gap[r, 1:1 + len(it)] = g
        typ[r, 1:1 + len(it)] = t
        pos[r] = len(it)
    return tok, gap, pos, typ


# ---------------------------------------------------------------------------------------------- numpy model
class NPModel:
    def __init__(self, z):
        self.cfg = json.loads(str(z["cfg"]))
        self.W = {k: z[k] for k in z.files if k not in ("cfg", "vocab", "meta")}
        self.vocab = json.loads(str(z["vocab"])) if "vocab" in z.files else None
        meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
        self.exposure = meta.get("exposure", True)
        self.n_items, self.maxlen, self.d = self.cfg["n_items"], self.cfg["maxlen"], self.cfg["d"]
        self.typed = bool(self.cfg.get("typed", False))
        self.layers, self.heads = self.cfg["layers"], self.cfg["heads"]


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return NPModel(z)


def _ln(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    v = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(v + eps) * w + b


def _erf(x):
    """Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7): numpy has no erf and scipy costs import time."""
    s = np.sign(x); x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _encode_last(m, tok, gap, typ, pos):
    """Hidden state at position pos[r] for each row: (n, d). Pre-norm encoder, causal, eval mode (no dropout)."""
    W, d, H = m.W, m.d, m.heads
    n, L = tok.shape
    dh = d // H
    e_tok = W["emb"][tok]
    if "type_gate" in W:
        e_tok = e_tok * W["type_gate"][typ][..., None]
    x = e_tok + W["pos"][None, :L]
    if "gap" in W:
        x = x + W["gap"][gap]
    if "typ" in W:
        x = x + W["typ"][typ]
    x = x.astype(np.float32)
    mask = np.triu(np.ones((L, L), bool), 1)
    rows = np.arange(n)
    for li in range(m.layers):
        p = f"l{li}."
        last = li == m.layers - 1
        y = _ln(x, W[p + "n1w"], W[p + "n1b"])
        qkv = y @ W[p + "inw"].T + W[p + "inb"]                       # (n, L, 3d)
        q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
        if last:                                                    # only the query row we need
            q = q[rows, pos][:, None]                              # (n, 1, d)
        Lq = q.shape[1]
        q = q.reshape(n, Lq, H, dh).transpose(0, 2, 1, 3)
        k = k.reshape(n, L, H, dh).transpose(0, 2, 1, 3)
        v = v.reshape(n, L, H, dh).transpose(0, 2, 1, 3)
        s = q @ k.transpose(0, 1, 3, 2) / math.sqrt(dh)               # (n, H, Lq, L)
        if last:
            s = np.where(np.arange(L)[None, None, None, :] > pos[:, None, None, None], -np.inf, s)
        else:
            s = np.where(mask[None, None], -np.inf, s)
        s = s - s.max(-1, keepdims=True)
        e = np.exp(s)
        a = (e / e.sum(-1, keepdims=True)) @ v                      # (n, H, Lq, dh)
        a = a.transpose(0, 2, 1, 3).reshape(n, Lq, d) @ W[p + "outw"].T + W[p + "outb"]
        xr = x[rows, pos][:, None] if last else x
        x = xr + a
        y = _ln(x, W[p + "n2w"], W[p + "n2b"])
        f = np.maximum(y @ W[p + "l1w"].T + W[p + "l1b"], 0.0) @ W[p + "l2w"].T + W[p + "l2b"]
        x = x + f
    h = _ln(x[:, 0], W["lnw"], W["lnb"])                           # (n, d)
    if m.cfg.get("mean_pool", True):
        valid = (np.arange(L)[None] <= pos[:, None]) & (tok > 0) & (tok != m.n_items + 1)
        wp = valid & (np.isin(typ, CLICK_TYPES) if m.typed else True)
        e = W["emb"][tok]
        h = h + W["mp_scale"] * (e * wp[..., None]).sum(1) / np.maximum(wp.sum(1), 1)[:, None]
        if m.typed:
            wn = valid & ~np.isin(typ, CLICK_TYPES)
            h = h + W["mp_neg"] * (e * wn[..., None]).sum(1) / np.maximum(wn.sum(1), 1)[:, None]
    return h.astype(np.float32)


def _clicked_sets(m, tok, typ, pos):
    L = tok.shape[1]
    valid = (np.arange(L)[None] <= pos[:, None]) & (tok > 0) & (tok <= m.n_items)
    if m.typed:
        valid &= np.isin(typ, CLICK_TYPES)
    return valid


def utility(m, histories, cand, head="choice", bs=2048):
    """(u, c) like sasrec.utility(): u (n, k), -inf on padding; c (n,) no-click logit (zeros for head='next')."""
    cand = np.asarray(cand, np.int64)
    n, k = cand.shape
    U = np.zeros((n, k), np.float32); C = np.zeros(n, np.float32)
    W = m.W
    for s in range(0, n, bs):
        tok, gap, pos, typ = histories_to_tokens(histories[s:s + bs], m.n_items, m.maxlen, m.typed)
        h = _encode_last(m, tok, gap, typ, pos)
        c = cand[s:s + bs]
        pad = c < 0
        idx = np.where(pad, 0, np.where(c < m.n_items, c + 1, m.n_items + 2))
        valid = _clicked_sets(m, tok, typ, pos)
        t = np.where(valid, tok, -7)
        rep = (idx[:, :, None] == t[:, None, :]).any(-1).astype(np.float32)
        u = np.einsum("nd,nkd->nk", h, W["emb"][idx])
        if head == "choice":
            u = u + W["b_choice"][idx] + W["w_rep"][1] * rep
            z = h @ W["nc0w"].T + W["nc0b"]
            C[s:s + bs] = (_gelu(z) @ W["nc2w"].T + W["nc2b"])[:, 0] + W["nc_bias"]
        else:
            u = u + W["b_next"][idx] + W["w_rep"][0] * rep
        U[s:s + bs] = np.where(pad, -np.inf, u)
    return U, C


def score(m, histories, cand, out="prob", head=None):
    head = head or ("choice" if m.exposure else "next")
    u, c = utility(m, histories, cand, head)
    z = u - c[:, None]
    if out == "logit":
        return z
    with np.errstate(over="ignore"):
        p = 1.0 / (1.0 + np.exp(-z))
    return np.where(np.isfinite(u), p, -np.inf)


def candidates(m, histories, k, head=None, exclude_history=False, bs=1024):
    head = head or ("choice" if m.exposure else "next")
    W = m.W
    E = W["emb"][1:m.n_items + 1]
    b = (W["b_choice"] if head == "choice" else W["b_next"])[1:m.n_items + 1]
    wr = W["w_rep"][1 if head == "choice" else 0]
    out = []
    for s in range(0, len(histories), bs):
        tok, gap, pos, typ = histories_to_tokens(histories[s:s + bs], m.n_items, m.maxlen, m.typed)
        h = _encode_last(m, tok, gap, typ, pos)
        z = h @ E.T + b
        valid = _clicked_sets(m, tok, typ, pos)
        r_, c_ = np.nonzero(valid)
        rep = np.zeros_like(z, dtype=bool)
        rep[r_, tok[r_, c_] - 1] = True
        z = z + wr * rep
        if exclude_history:
            z = np.where(rep, -np.inf, z)
        kk = min(k, m.n_items)
        top = np.argpartition(-z, kk - 1, axis=1)[:, :kk]
        o = np.argsort(-np.take_along_axis(z, top, 1), axis=1, kind="stable")
        out.append(np.take_along_axis(top, o, 1))
    res = np.concatenate(out) if out else np.zeros((0, k), np.int64)
    if res.shape[1] < k:
        res = np.concatenate([res, np.full((len(res), k - res.shape[1]), -1)], 1)
    return res
