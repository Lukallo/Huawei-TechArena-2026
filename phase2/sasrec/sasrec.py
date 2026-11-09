"""SASRec (Kang & McAuley 2018) template for Phase 2: causal self-attention over a user's click history.

Two heads share one sequence encoder and one (tied) item-embedding table:
  "next"    classic SASRec: which item will the user click next (over the whole catalogue). Trained with sampled
            softmax: the true next click vs `n_neg` uniform random items, plus (optional) the other items shown in
            the slate where that click happened as hard negatives. Its item bias absorbs exposure popularity.
  "choice"  exposure-aware head (flag `exposure=True`, needs slate rows): for every shown slate, an MNL over the
            shown items plus a learned per-user no-click option, trained on ALL slates (no-click ones included).
            Utility u_i = h . E_i + b_i + w_rep * 1[i in history]; no-click logit c = MLP(h).
            score() returns sigmoid(u_i - c) = P(click | item i is offered alone) under that MNL; lane C can rebuild
            a multi-offer MNL from utility() (u, c).

    from phase2.sasrec.sasrec import build_sequences, fit, score, candidates, save, load
    seq = build_sequences(train_rows)                     # Phase 1-format rows (polars / pandas / csv path)
    m = fit(seq, epochs=20, time_budget_s=600)            # device auto (cuda if available); amp="bf16" optional
    p = score(m, histories, cand)                         # (n_users, k) P(click), -inf on padding (cand == -1)
    top = candidates(m, histories, k=50)                  # (n_users, k) item ids from the choice head

Histories follow phase2/INTERFACE.md: list of (item_id, timestamp, response) per user; response 1 = click / play,
0 = shown-not-chosen / skip, 2 = replay, 3 = shown. A v1 model ignores non-clicks; a typed model (v2:
build_sequences(skips=n) + fit(typed=True), automatic when skips > 0) feeds every entry with an event-type embedding.
fit(loss="full") trains the next-click head with a full-catalogue softmax. export_numpy() + sasrec_np.py score
without torch. Item ids are dense ints 0..n_items-1; if the training rows had string
ids, encode_items(m, ids) maps them with the vocabulary stored in the model (unknown -> -1, scored as an OOV item).

**Risk:** developed on CPU only. On the H100 run `python phase2/sasrec/test_sasrec.py --smoke` FIRST (< 60 s); it
also runs the bf16 self-test. fit(amp="bf16") silently falls back to fp32 when gpu_selftest() fails.
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:                # torch-free helpers, shared with the numpy inference path (sasrec_np.py)
    from .sasrec_np import N_GAP, N_TYPE, CLICK_TYPES, _gap_bucket, histories_to_tokens  # noqa: F401
except ImportError:
    import os as _os
    sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from sasrec_np import N_GAP, N_TYPE, CLICK_TYPES, _gap_bucket, histories_to_tokens  # noqa: F401


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _log(msg, verbose=True):
    if verbose:
        print("[sasrec]", msg, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------------------------------- data
def _to_polars(rows):
    import polars as pl
    if isinstance(rows, str):
        return pl.read_csv(rows, infer_schema_length=50_000)
    if isinstance(rows, pl.DataFrame):
        return rows
    return pl.from_pandas(rows)


def build_sequences(rows, before=None, item_vocab=None, maxlen=50, skips=0, skip_seed=0, verbose=True):
    """Phase 1-format rows -> training structure for fit().

    rows: polars/pandas DataFrame or csv path. Required columns user_id, item_id, timestamp, clicked; optional
    event_id (else a slate = user_id + timestamp), history_item_ids / history_timestamps (JSON lists or list columns;
    they add clicks that happened before the first row, e.g. a warm-up period).
    before: keep only rows with timestamp < before (a leak-free time split).
    item_vocab: list of item ids in index order (shared factorisation with other lanes). Default: integer ids are
    used as they are; string ids are factorised (sorted) and the vocabulary is stored in the model.
    skips: 0 = click tokens only (v1). n > 0 (or "all") = also n random shown-not-clicked items of every slate as
    typed "skip" tokens (v2; train with fit(typed=True)). On Phase 1-format data, clicked = play, shown-not-clicked = skip.
    Returns a dict of numpy arrays (chunks of the click sequences + slate events)."""
    import polars as pl
    t0 = time.monotonic()
    df = _to_polars(rows)
    if before is not None:
        df = df.filter(pl.col("timestamp") < before)
    has_hist = "history_item_ids" in df.columns and "history_timestamps" in df.columns
    ekey = "event_id" if "event_id" in df.columns else None
    if ekey is None:
        df = df.with_columns((pl.col("user_id").cast(pl.Utf8) + "|" + pl.col("timestamp").cast(pl.Utf8)).alias("_ev"))
        ekey = "_ev"
    ev = (df.group_by(ekey, maintain_order=True)
            .agg(pl.col("user_id").first(), pl.col("timestamp").first(), pl.col("item_id"), pl.col("clicked"),
                 *([pl.col("history_item_ids").first(), pl.col("history_timestamps").first()] if has_hist else [])))
    int_ids = df.schema["item_id"].is_integer()
    # click log = clicked rows  U  history columns (deduplicated on user, item, ts)
    cu = [df.filter(pl.col("clicked") == 1).select("user_id", "item_id", "timestamp")]
    if has_hist:
        h = ev.select("user_id", "history_item_ids", "history_timestamps")
        if h.schema["history_item_ids"] == pl.Utf8:
            h = h.with_columns(pl.col("history_item_ids").str.json_decode(pl.List(pl.Int64 if int_ids else pl.Utf8)),
                               pl.col("history_timestamps").str.json_decode(pl.List(pl.Int64)))
        h = (h.unique(subset=["user_id", "history_timestamps"])     # identical histories repeat across events
              .explode(["history_item_ids", "history_timestamps"]).drop_nulls()
              .rename({"history_item_ids": "item_id", "history_timestamps": "timestamp"}))
        cu.append(h.select(pl.col("user_id"), pl.col("item_id").cast(df.schema["item_id"]),
                           pl.col("timestamp").cast(df.schema["timestamp"])))
    clicks = pl.concat(cu).unique().sort(["user_id", "timestamp", "item_id"])

    # item factorisation
    if item_vocab is not None:
        vocab = list(item_vocab)
    elif int_ids:
        vocab = None
    else:
        vocab = sorted(set(df["item_id"].unique().to_list()) | set(clicks["item_id"].unique().to_list()))
    if vocab is None:
        n_items = int(max(df["item_id"].max(), clicks["item_id"].max() if len(clicks) else 0)) + 1
        enc = lambda s: s.to_numpy().astype(np.int64)
    else:
        n_items = len(vocab)
        lut = pl.DataFrame({"_k": [str(v) for v in vocab], "_i": np.arange(n_items, dtype=np.int64)})
        enc = lambda s: (pl.DataFrame({"_k": s.cast(pl.Utf8)}).join(lut, on="_k", how="left", maintain_order="left")
                         ["_i"].fill_null(-1).to_numpy())
    c_user = clicks["user_id"].cast(pl.Utf8).to_numpy()
    c_item = enc(clicks["item_id"])
    c_ts = clicks["timestamp"].to_numpy().astype(np.int64)
    ok = c_item >= 0
    c_user, c_item, c_ts = c_user[ok], c_item[ok], c_ts[ok]

    e_user = ev["user_id"].cast(pl.Utf8).to_numpy()
    e_ts = ev["timestamp"].to_numpy().astype(np.int64)
    K = int(ev["item_id"].list.len().max())
    flat = (ev.select(pl.col("item_id"), pl.col("clicked")).with_row_index("_r").explode(["item_id", "clicked"])
              .with_columns(pl.int_range(pl.len()).over("_r").alias("_p")))
    fi = enc(flat["item_id"])
    r = flat["_r"].to_numpy().astype(np.int64)
    pos = flat["_p"].to_numpy().astype(np.int64)
    slate = np.full((len(ev), K), -1, np.int64)
    slate[r, pos] = fi
    clk = flat["clicked"].to_numpy().astype(np.int64)
    y = np.full(len(ev), K, np.int64)                    # K = no-click
    hit = np.flatnonzero(clk == 1)
    y[r[hit]] = pos[hit]

    # token log: clicks (type 1 = play) + optionally `skips` shown-not-clicked items per slate (type 2 = skip).
    # Order per user: time, then clicks before skips inside a timestamp (so the state before a click never sees
    # its own slate), then item.
    t_user, t_item, t_ts, t_typ = c_user, c_item, c_ts, np.ones(len(c_item), np.int64)
    n_skip = 0
    if skips:
        rng = np.random.default_rng(skip_seed)
        key = rng.random(slate.shape)
        key[(slate < 0) | (np.arange(K)[None] == y[:, None])] = np.inf
        ns = K if skips == "all" else int(skips)
        o = np.argsort(key, 1)[:, :ns]
        okk = np.isfinite(np.take_along_axis(key, o, 1))
        er, _ = np.nonzero(okk)
        s_item = np.take_along_axis(slate, o, 1)[okk]
        n_skip = len(s_item)
        t_user = np.concatenate([c_user, e_user[er]])
        t_item = np.concatenate([c_item, s_item])
        t_ts = np.concatenate([c_ts, e_ts[er]])
        t_typ = np.concatenate([t_typ, np.full(n_skip, 2, np.int64)])
    o = np.lexsort((t_item, t_typ, t_ts, t_user))
    t_user, t_item, t_ts, t_typ = t_user[o], t_item[o], t_ts[o], t_typ[o]

    # per-user sequences -> chunks of length L = maxlen (+ BOS at position 0)
    L = maxlen + 1
    users = np.unique(np.concatenate([t_user, e_user]))
    cub = {}
    if len(t_user):
        b = np.r_[0, np.flatnonzero(t_user[1:] != t_user[:-1]) + 1, len(t_user)]
        cub = {t_user[s]: (s, e) for s, e in zip(b[:-1], b[1:])}
    eo = np.lexsort((e_ts, e_user))
    e_user_s = e_user[eo]
    eb = np.r_[0, np.flatnonzero(e_user_s[1:] != e_user_s[:-1]) + 1, len(eo)] if len(eo) else np.r_[0]
    eub = {e_user_s[s]: eo[s:e] for s, e in zip(eb[:-1], eb[1:])}
    tok, gap, tgt, hneg, typ = [], [], [], [], []
    ev_chunk = np.full(len(ev), -1, np.int64)
    ev_pos = np.zeros(len(ev), np.int64)
    n_tgt = 0
    for u in users:
        s0, s1 = cub.get(u, (0, 0))
        it, ts, ty = t_item[s0:s1], t_ts[s0:s1], t_typ[s0:s1]
        n = len(it)
        gb = _gap_bucket(ts)
        # hard negatives for click k: the slate (if observed) whose click it is
        hn = {}
        evs = eub.get(u, np.empty(0, np.int64))
        if len(evs):
            k_of = np.searchsorted(ts, e_ts[evs], side="left")     # tokens strictly before the event
            for e, k in zip(evs, k_of):
                if y[e] < K and k < n and it[k] == slate[e, y[e]] and ts[k] == e_ts[e] and ty[k] == 1:
                    hn[k] = np.delete(slate[e], y[e])
        else:
            k_of = np.empty(0, np.int64)
        starts = list(range(0, max(n, 1), maxlen))
        c0 = len(tok)
        for ci, s in enumerate(starts):
            e = min(s + maxlen, n)
            t_ = np.zeros(L, np.int64); g_ = np.zeros(L, np.int64); y_ = np.zeros(L, np.int64)
            ty_ = np.zeros(L, np.int64)
            h_ = np.zeros((L, max(K - 1, 1)), np.int64)
            t_[0], g_[0] = -2, 1                                   # -2 = BOS (mapped below)
            t_[1:1 + e - s] = it[s:e]
            g_[1:1 + e - s] = gb[s:e]
            ty_[1:1 + e - s] = ty[s:e]
            for j in range(0 if s == 0 else 1, e - s + 1):          # state k = s + j predicts token k if a click
                k = s + j
                if k < n and ty[k] in CLICK_TYPES:
                    y_[j] = it[k] + 1
                    n_tgt += 1
                    if k in hn:
                        h_[j, :K - 1] = hn[k] + 1
            tok.append(t_); gap.append(g_); tgt.append(y_); hneg.append(h_); typ.append(ty_)
        for e, k in zip(evs, k_of):                                 # state k -> (chunk, position)
            if k == 0:
                ev_chunk[e], ev_pos[e] = c0, 0
            else:
                ci = (k - 1) // maxlen
                ev_chunk[e], ev_pos[e] = c0 + ci, k - 1 - starts[ci] + 1
    tok = np.stack(tok)
    tok = np.where(tok == -2, n_items + 1, np.where(tok >= 0, tok + 1, 0))
    tok[:, 0] = n_items + 1
    hneg = np.stack(hneg)
    hneg = np.where(hneg > 0, hneg, 0)
    slate_idx = np.where(slate >= 0, slate + 1, 0)
    # events sorted by chunk (CSR) for batching
    o = np.argsort(ev_chunk, kind="stable")
    off = np.searchsorted(ev_chunk[o], np.arange(len(tok) + 1))
    out = dict(tok=tok, gap=np.stack(gap), tgt=np.stack(tgt), hneg=hneg, typ=np.stack(typ), skips=skips, ev_pos=ev_pos[o], ev_chunk=ev_chunk[o],
               ev_slate=slate_idx[o], ev_y=y[o], ev_off=off, n_items=n_items, maxlen=maxlen,
               vocab=None if vocab is None else [str(v) for v in vocab], item_clicks=np.bincount(c_item, minlength=n_items))
    _log(f"build_sequences: {len(users):,} users, {len(c_item):,} clicks, {n_skip:,} skip tokens, {n_tgt:,} next-click targets, "
         f"{len(ev):,} slates ({(y < K).mean():.3f} with a click), {len(tok):,} chunks, {n_items:,} items "
         f"({time.monotonic() - t0:.1f}s)", verbose)
    return out


def encode_items(model, ids):
    """Map raw item ids to the model's dense ints (unknown -> -1)."""
    m = model[0] if isinstance(model, tuple) else model
    if m.vocab is None:
        return np.asarray(ids, np.int64)
    lut = {v: i for i, v in enumerate(m.vocab)}
    return np.array([lut.get(str(x), -1) for x in ids], np.int64)


# ---------------------------------------------------------------------------------------------------------- model
class SASRec(nn.Module):
    """Index space: 0 pad, 1..n items, n+1 BOS, n+2 OOV."""

    def __init__(self, n_items, maxlen=50, d=64, heads=2, layers=2, dropout=0.2, use_gap=True, use_rep=True, emb_std=0.05,
                 mean_pool=True, typed=False, skip_gate=True):
        super().__init__()
        self.n_items, self.maxlen, self.d = n_items, maxlen, d
        self.cfg = dict(n_items=n_items, maxlen=maxlen, d=d, heads=heads, layers=layers, dropout=dropout,
                        use_gap=use_gap, use_rep=use_rep, emb_std=emb_std, mean_pool=mean_pool, typed=typed,
                        skip_gate=skip_gate)
        self.vocab = None
        self.emb = nn.Embedding(n_items + 3, d, padding_idx=0)
        nn.init.normal_(self.emb.weight, std=emb_std)
        with torch.no_grad():
            self.emb.weight[0].zero_(); self.emb.weight[n_items + 2].zero_()
        self.pos = nn.Embedding(maxlen + 1, d)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.gap = nn.Embedding(N_GAP, d) if use_gap else None
        if use_gap:
            nn.init.normal_(self.gap.weight, std=0.02)
        self.typed = typed            # v2: event-type embedding (play / skip / replay / shown), zero-initialised
        self.typ = nn.Embedding(N_TYPE, d) if typed else None
        if typed:
            nn.init.zeros_(self.typ.weight)
        self.mp_neg = nn.Parameter(torch.tensor(0.0)) if typed else None   # scale of the causal mean of skip items
        # per-type gate on the item embedding of a token: 1 for BOS / clicks, 0 at init for skip / shown, so a skip
        # token starts as a pure "something was skipped here" marker (the state at a skip position is not dominated
        # by a random skipped item) and learns how much of the item identity to let in.
        self.skip_gate = bool(typed and skip_gate)
        if self.skip_gate:
            self.type_gate = nn.Parameter(torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0]))
        self.drop = nn.Dropout(dropout)
        lay = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.b_next = nn.Parameter(torch.zeros(n_items + 3))
        self.b_choice = nn.Parameter(torch.zeros(n_items + 3))
        self.use_rep = use_rep
        self.mean_pool = mean_pool
        self.mp_scale = nn.Parameter(torch.tensor(1.0))
        self.w_rep = nn.Parameter(torch.zeros(2))                          # [next, choice]
        self.nc = nn.Sequential(nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        self.nc_bias = nn.Parameter(torch.tensor(1.0))
        self.register_buffer("causal", torch.triu(torch.ones(maxlen + 1, maxlen + 1, dtype=torch.bool), 1), persistent=False)

    def _click_mask(self, tok, typ):
        """Real item tokens that are clicks (all item tokens for a v1 model)."""
        m = (tok > 0) & (tok != self.n_items + 1)
        if self.typed and typ is not None:
            m = m & ((typ == CLICK_TYPES[0]) | (typ == CLICK_TYPES[1]))
        return m

    def encode(self, tok, gap, typ=None):
        """(B, L) -> (B, L, d). Left-aligned with BOS at 0 and padding at the end, so the causal mask alone keeps
        every real position away from padding (no key-padding mask, no all-masked rows, no NaN)."""
        L = tok.shape[1]
        e_tok = self.emb(tok)
        if self.skip_gate and typ is not None:
            e_tok = e_tok * self.type_gate[typ][..., None]
        x = e_tok + self.pos.weight[None, :L]
        if self.gap is not None:
            x = x + self.gap(gap)
        if self.typ is not None and typ is not None:
            x = x + self.typ(typ)
        x = self.drop(x)
        h = self.ln(self.enc(x, mask=self.causal[:L, :L], is_causal=True))
        if self.mean_pool:          # residual causal mean of the history item embeddings (a taste shortcut)
            w = self._click_mask(tok, typ).to(h.dtype)
            emb = self.emb(tok).to(h.dtype)
            e = emb * w[..., None]
            h = h + self.mp_scale * e.cumsum(1) / w.cumsum(1).clamp(min=1)[..., None]
            if self.typed and typ is not None:   # skip / shown tokens: a separate (negative-taste) mean
                wn = ((tok > 0) & (tok != self.n_items + 1) & (typ != 0)).to(h.dtype) - w
                h = h + self.mp_neg * (emb * wn[..., None]).cumsum(1) / wn.cumsum(1).clamp(min=1)[..., None]
        return h

    def rep(self, tok, qpos, cand, typ=None):
        """1[cand in the clicks among tok[:, 1..qpos]]: tok (B, L), qpos (B,), cand (B, K) -> (B, K) float."""
        if not self.use_rep:
            return torch.zeros(cand.shape, device=cand.device)
        L = tok.shape[1]
        valid = (torch.arange(L, device=tok.device)[None] <= qpos[:, None]) & (tok > 0) & (tok <= self.n_items)
        if self.typed and typ is not None:
            valid = valid & self._click_mask(tok, typ)
        t = torch.where(valid, tok, torch.full_like(tok, -7))
        return (cand[:, :, None] == t[:, None, :]).any(-1).float()

    def choice_logits(self, h, cand, rep):
        """h (B, d), cand (B, K) index space -> utilities (B, K), no-click logit (B,)."""
        u = (h[:, None, :] * self.emb(cand)).sum(-1) + self.b_choice[cand] + self.w_rep[1] * rep
        return u, self.nc(h).squeeze(-1) + self.nc_bias

    def next_logits(self, h, cand, rep):
        return (h[:, None, :] * self.emb(cand)).sum(-1) + self.b_next[cand] + self.w_rep[0] * rep


# ------------------------------------------------------------------------------------------------------- training
def gpu_selftest(verbose=True):
    """True iff CUDA is present and a bf16-autocast forward/backward matches fp32 and stays finite."""
    if not torch.cuda.is_available():
        _log("gpu_selftest: no CUDA", verbose)
        return False
    try:
        dev = torch.device("cuda")
        torch.manual_seed(0)
        m = SASRec(500, maxlen=20, d=32).to(dev)
        tok = torch.randint(1, 501, (64, 21), device=dev); tok[:, 0] = 501
        gap = torch.randint(0, N_GAP, (64, 21), device=dev)
        m.eval()
        with torch.no_grad():
            a = m.encode(tok, gap)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                b = m.encode(tok, gap).float()
        rel = ((a - b).norm() / a.norm()).item()
        m.train()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = m.encode(tok, gap)[:, -1]
            u, c = m.choice_logits(h, tok[:, 1:6], torch.zeros(64, 5, device=dev))
        loss = F.cross_entropy(torch.cat([u, c[:, None]], 1).float(), torch.zeros(64, dtype=torch.long, device=dev))
        loss.backward()
        ok = math.isfinite(rel) and rel < 0.05 and all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        _log(f"gpu_selftest: {torch.cuda.get_device_name(0)} torch {torch.__version__} CUDA {torch.version.cuda} "
             f"bf16 rel.err {rel:.4f} -> {'PASS' if ok else 'FAIL'}", verbose)
        return bool(ok)
    except Exception as ex:  # noqa: BLE001  (any failure means: do not use bf16)
        _log(f"gpu_selftest: FAIL ({type(ex).__name__}: {ex})", verbose)
        return False


def _auc(y, p):
    y = np.asarray(y).ravel().astype(bool); p = np.asarray(p, np.float64).ravel()
    from scipy.stats import rankdata
    r = rankdata(p)
    npos, nneg = y.sum(), (~y).sum()
    return float((r[y].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


def fit(seq, epochs=20, bs=32, lr=2e-3, wd=1e-4, d=32, heads=2, layers=2, dropout=0.2, n_neg=100,
        exposure=True, hard_neg=True, w_next=3.0, w_choice=1.0, use_gap=True, use_rep=True, emb_std=0.05, mean_pool=True, seed=0,
        amp=None, time_budget_s=None, val=None, verbose=True, dev=None, typed=None, loss="sampled"):
    """Train on build_sequences() output. Returns the model (on `dev`, default cuda if available).
    exposure: train the choice head on shown slates (no-click slates included). hard_neg: shown-not-clicked items of
    the clicking slate as extra negatives in the next-click softmax. val: (histories, cand, y) -> keep the epoch
    with the best global AUC of score(). amp: "bf16" (CUDA only, after gpu_selftest()) or None.
    typed: event-type embedding + skip mean-pool (v2). Default: on iff build_sequences(skips > 0) added skip tokens.
    loss: next-click loss, "sampled" (true click vs n_neg uniform + hard negatives; v1) or "full" (softmax over the
    whole catalogue; n_neg / hard_neg are then unused). Memory per batch ~ targets x n_items floats."""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = dev or device()
    use_amp = amp == "bf16" and dev.type == "cuda" and gpu_selftest(verbose)
    if amp == "bf16" and not use_amp:
        _log("bf16 requested but unavailable or self-test failed: training in fp32", verbose)
    n_items, maxlen = seq["n_items"], seq["maxlen"]
    if typed is None:
        typed = bool(seq.get("skips"))
    loss_kind = loss
    assert loss_kind in ("sampled", "full"), loss_kind
    m = SASRec(n_items, maxlen, d, heads, layers, dropout, use_gap, use_rep, emb_std, mean_pool, typed).to(dev)
    m.train_cfg = dict(epochs=epochs, bs=bs, lr=lr, loss=loss, skips=seq.get("skips", 0), w_next=w_next)
    m.vocab = seq.get("vocab")
    m.exposure = bool(exposure and len(seq["ev_y"]))
    m.item_clicks = np.asarray(seq["item_clicks"])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    T = {k: torch.as_tensor(seq[k]) for k in ("tok", "gap", "tgt", "hneg", "ev_pos", "ev_chunk", "ev_slate", "ev_y")}
    T["typ"] = torch.as_tensor(seq["typ"]) if "typ" in seq else torch.zeros_like(T["tok"])
    allc = torch.arange(1, n_items + 1, device=dev)
    off = seq["ev_off"]
    C = len(seq["tok"])
    gen = torch.Generator().manual_seed(seed)
    t0 = time.monotonic()
    best, best_state = -np.inf, None
    m.history = []
    for ep in range(epochs):
        m.train()
        perm = np.random.permutation(C)
        tot_n, tot_c, nb = 0.0, 0.0, 0
        for s in range(0, C, bs):
            ci = perm[s:s + bs]
            cit = torch.as_tensor(ci)
            tok, gap = T["tok"][cit].to(dev), T["gap"][cit].to(dev)
            tgt, hneg = T["tgt"][cit].to(dev), T["hneg"][cit].to(dev)
            typ = T["typ"][cit].to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
                H = m.encode(tok, gap, typ)                                       # (B, L, d)
                # next-click sampled softmax at every state with a target
                sel = tgt > 0
                bi, pi = sel.nonzero(as_tuple=True)
                loss = torch.zeros((), device=dev)
                ln = lc = torch.zeros((), device=dev)
                if len(bi) and w_next > 0 and loss_kind == "full":
                    # full-catalogue softmax: logits over all n_items for every target state
                    Lq = tok.shape[1]
                    vm = (torch.arange(Lq, device=dev)[None] <= pi[:, None]) & (tok[bi] <= n_items) & m._click_mask(tok[bi], typ[bi])
                    rp = torch.zeros(len(bi), n_items + 1, device=dev)
                    rp.scatter_add_(1, torch.where(vm, tok[bi], torch.zeros_like(tok[bi])), vm.float())
                    rp = rp[:, 1:].clamp(max=1.0) if m.use_rep else torch.zeros(len(bi), n_items, device=dev)
                    lg = (H[bi, pi] @ m.emb.weight[1:n_items + 1].T + m.b_next[allc] + m.w_rep[0] * rp).float()
                    ln = F.cross_entropy(lg, tgt[bi, pi] - 1)
                    loss = loss + w_next * ln
                elif len(bi) and w_next > 0:
                    neg = torch.randint(1, n_items + 1, (len(bi), n_neg), generator=gen).to(dev)
                    parts = [tgt[bi, pi][:, None], neg] + ([hneg[bi, pi]] if hard_neg else [])
                    cand = torch.cat(parts, 1)
                    lg = m.next_logits(H[bi, pi], cand, m.rep(tok[bi], pi, cand, typ[bi])).float()
                    bad = (cand == 0) | ((cand == cand[:, :1]) & (torch.arange(cand.shape[1], device=dev) > 0))
                    lg = lg.masked_fill(bad, -1e4)
                    ln = F.cross_entropy(lg, torch.zeros(len(bi), dtype=torch.long, device=dev))
                    loss = loss + w_next * ln
                if m.exposure and w_choice > 0:
                    eidx = np.concatenate([np.arange(off[c], off[c + 1]) for c in ci])
                    if len(eidx):
                        et = torch.as_tensor(eidx)
                        row = torch.as_tensor(np.repeat(np.arange(len(ci)), off[ci + 1] - off[ci])).to(dev)
                        ep_ = T["ev_pos"][et].to(dev)
                        sl, ey = T["ev_slate"][et].to(dev), T["ev_y"][et].to(dev)
                        u, c = m.choice_logits(H[row, ep_], sl, m.rep(tok[row], ep_, sl, typ[row]))
                        u = u.float().masked_fill(sl == 0, -1e4)
                        lc = F.cross_entropy(torch.cat([u, c.float()[:, None]], 1), ey)
                        loss = loss + w_choice * lc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            tot_n += float(ln.detach()); tot_c += float(lc.detach()); nb += 1
        rec = dict(epoch=ep + 1, next_loss=tot_n / nb, choice_loss=tot_c / nb, sec=time.monotonic() - t0)
        msg = f"epoch {ep + 1}/{epochs} next {rec['next_loss']:.4f} choice {rec['choice_loss']:.4f} ({rec['sec']:.0f}s, {dev.type})"
        if val is not None:
            p = score(m, val[0], val[1])
            vy = np.asarray(val[2]); keep = np.asarray(val[1]) >= 0
            rec["val_auc"] = _auc(vy[keep], p[keep])
            msg += f" val AUC {rec['val_auc']:.5f}"
            if rec["val_auc"] > best:
                best, best_state = rec["val_auc"], {k: v.detach().clone() for k, v in m.state_dict().items()}
        m.history.append(rec)
        _log(msg, verbose)
        if time_budget_s and time.monotonic() - t0 > time_budget_s:
            _log("time budget reached; stopping", verbose)
            break
    if best_state is not None:
        m.load_state_dict(best_state)
    m.eval()
    return m


# -------------------------------------------------------------------------------------------------------- scoring
@torch.no_grad()
def _hidden(m, histories, bs=2048):
    dev = next(m.parameters()).device
    tok, gap, pos, typ = histories_to_tokens(histories, m.n_items, m.maxlen, getattr(m, "typed", False))
    Hs, toks, poss, typs = [], [], [], []
    for s in range(0, len(tok), bs):
        t = torch.as_tensor(tok[s:s + bs], device=dev); g = torch.as_tensor(gap[s:s + bs], device=dev)
        p = torch.as_tensor(pos[s:s + bs], device=dev); y = torch.as_tensor(typ[s:s + bs], device=dev)
        H = m.encode(t, g, y).float()
        Hs.append(H[torch.arange(len(t), device=dev), p]); toks.append(t); poss.append(p); typs.append(y)
    return Hs, toks, poss, typs


def _cand_idx(m, cand, dev):
    c = torch.as_tensor(np.asarray(cand, np.int64), device=dev)
    pad = c < 0
    idx = torch.where(pad, torch.zeros_like(c), torch.where(c < m.n_items, c + 1, torch.full_like(c, m.n_items + 2)))
    return idx, pad


@torch.no_grad()
def utility(m, histories, cand, head="choice", bs=2048):
    """Raw (u, c): u (n, k) utilities (-inf on padding), c (n,) no-click logit (choice head; zeros for 'next')."""
    m.eval()
    dev = next(m.parameters()).device
    Hs, toks, poss, typs = _hidden(m, histories, bs)
    us, cs = [], []
    for j, (H, t, p, y) in enumerate(zip(Hs, toks, poss, typs)):
        idx, pad = _cand_idx(m, np.asarray(cand)[j * bs:(j + 1) * bs], dev)
        rep = m.rep(t, p, idx, y)
        if head == "choice":
            u, c = m.choice_logits(H, idx, rep)
        else:
            u, c = m.next_logits(H, idx, rep), torch.zeros(len(H), device=dev)
        us.append(u.float().masked_fill(pad, -math.inf).cpu().numpy()); cs.append(c.float().cpu().numpy())
    k = np.asarray(cand).shape[1]
    return (np.concatenate(us) if us else np.zeros((0, k))), (np.concatenate(cs) if cs else np.zeros(0))


def score(m, histories, cand, out="prob", head=None):
    """INTERFACE score(): (n_users, k) P(click | item offered alone) = sigmoid(u - c) from the choice head
    (next head if the model was trained without exposure: sigmoid of its logit, comparable within a user only).
    out="logit" returns u - c. Padding (cand == -1) gets -inf."""
    head = head or ("choice" if getattr(m, "exposure", True) else "next")
    u, c = utility(m, histories, cand, head)
    z = u - c[:, None]
    if out == "logit":
        return z
    with np.errstate(over="ignore"):
        p = 1.0 / (1.0 + np.exp(-z))
    return np.where(np.isfinite(u), p, -np.inf)


@torch.no_grad()
def candidates(m, histories, k, head=None, exclude_history=False, bs=1024):
    """INTERFACE candidates(): (n_users, k) top-k item ids over the whole catalogue (choice head by default:
    what the user would pick if offered, independent of how often the item is shown)."""
    head = head or ("choice" if getattr(m, "exposure", True) else "next")
    m.eval()
    dev = next(m.parameters()).device
    allc = torch.arange(1, m.n_items + 1, device=dev)
    Hs, toks, poss, typs = _hidden(m, histories, bs)
    out = []
    for H, t, p, y in zip(Hs, toks, poss, typs):
        z = H @ m.emb.weight[1:m.n_items + 1].T
        rep = torch.zeros_like(z)
        valid = (torch.arange(t.shape[1], device=dev)[None] <= p[:, None]) & (t > 0) & (t <= m.n_items) & m._click_mask(t, y)
        r_, c_ = valid.nonzero(as_tuple=True)
        rep[r_, t[r_, c_] - 1] = 1.0
        if head == "choice":
            z = z + m.b_choice[allc] + m.w_rep[1] * rep
        else:
            z = z + m.b_next[allc] + m.w_rep[0] * rep
        if exclude_history:
            z = z.masked_fill(rep > 0, -math.inf)
        out.append(torch.topk(z, min(k, m.n_items), 1).indices.cpu().numpy())
    res = np.concatenate(out) if out else np.zeros((0, k), np.int64)
    if res.shape[1] < k:
        res = np.concatenate([res, np.full((len(res), k - res.shape[1]), -1)], 1)
    return res


# ---------------------------------------------------------------------------------------------------- persistence
def save(m, path):
    torch.save({"state": {k: v.detach().cpu() for k, v in m.state_dict().items()}, "cfg": m.cfg,
                "vocab": m.vocab, "exposure": bool(getattr(m, "exposure", True)),
                "item_clicks": np.asarray(getattr(m, "item_clicks", np.zeros(m.n_items))).astype(np.int64).tolist(),
                "history": json.dumps(getattr(m, "history", [])),
                "train_cfg": json.dumps(getattr(m, "train_cfg", {}))}, path)


def load(path, dev=None):
    dev = dev or device()
    ck = torch.load(path, map_location=dev, weights_only=True)
    m = SASRec(**ck["cfg"]).to(dev)
    m.load_state_dict(ck["state"])
    m.vocab, m.exposure = ck["vocab"], ck["exposure"]
    m.item_clicks = np.asarray(ck["item_clicks"])
    m.history = json.loads(ck["history"])
    m.train_cfg = json.loads(ck.get("train_cfg", "{}"))
    m.eval()
    return m


def export_numpy(m, path):
    """Write every weight needed for inference to one .npz (float32) for sasrec_np.py (numpy-only scoring).
    Works from a GPU or CPU model. Returns the path."""
    sd = {k: v.detach().float().cpu().numpy() for k, v in m.state_dict().items()}
    W = {"emb": sd["emb.weight"], "pos": sd["pos.weight"], "lnw": sd["ln.weight"], "lnb": sd["ln.bias"],
         "b_next": sd["b_next"], "b_choice": sd["b_choice"], "w_rep": sd["w_rep"], "mp_scale": sd["mp_scale"],
         "nc0w": sd["nc.0.weight"], "nc0b": sd["nc.0.bias"], "nc2w": sd["nc.2.weight"], "nc2b": sd["nc.2.bias"],
         "nc_bias": sd["nc_bias"]}
    if m.gap is not None:
        W["gap"] = sd["gap.weight"]
    if getattr(m, "typed", False):
        W["typ"] = sd["typ.weight"]; W["mp_neg"] = sd["mp_neg"]
        if getattr(m, "skip_gate", False):
            W["type_gate"] = sd["type_gate"]
    for li in range(m.cfg["layers"]):
        p = f"enc.layers.{li}."
        for a, b in (("inw", "self_attn.in_proj_weight"), ("inb", "self_attn.in_proj_bias"),
                     ("outw", "self_attn.out_proj.weight"), ("outb", "self_attn.out_proj.bias"),
                     ("l1w", "linear1.weight"), ("l1b", "linear1.bias"), ("l2w", "linear2.weight"), ("l2b", "linear2.bias"),
                     ("n1w", "norm1.weight"), ("n1b", "norm1.bias"), ("n2w", "norm2.weight"), ("n2b", "norm2.bias")):
            W[f"l{li}.{a}"] = sd[p + b]
    W = {k: np.asarray(v, np.float32) for k, v in W.items()}
    extra = {"cfg": np.array(json.dumps(m.cfg)), "meta": np.array(json.dumps({"exposure": bool(getattr(m, "exposure", True))}))}
    if m.vocab is not None:
        extra["vocab"] = np.array(json.dumps(list(m.vocab)))
    np.savez(path, **W, **extra)
    return path


def n_params(m):
    return sum(p.numel() for p in m.parameters())
