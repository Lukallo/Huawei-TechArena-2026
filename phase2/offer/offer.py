"""Lane A offer agent: candidate generator + p(click) scorer + single-offer policy (phase2/INTERFACE.md). v2.

    import offer
    data = offer.load_phase1(["train.csv"])            # Phase 1 slate rows -> dense-int Rows (+ id maps)
    m = offer.OfferModel().fit(data.rows[0])           # item vectors + stats + GBDT (lib="auto"), all leak-free
    offer.set_model(m)                                 # module-level candidates/score/policy use it
    cand = offer.candidates(hs, k=50)                  # hs = list[list[(item, ts, response)]]
    p = offer.score(hs, cand)                          # p(accept) = P(play) + P(replay)
    P = offer.score_types(hs, cand)                    # {"play", "skip", "replay"} -> (n, k) each
    choice = offer.policy(P, cand, rival_p=None, objective="choice_share")
    m.observe(users, items, ts, responses)             # released responses: enables the new-item scorer

Responses (History entries): 0 = shown, not chosen; 1 = play / click; 2 = replay; 3 = skip (explicit).
Phase 1 data has 0 / 1 only. Taste and click features use responses 1 and 2; 0 and 3 are negatives.

Model (numpy + one GBDT library at inference; scipy only when fitting):
  * item vectors: truncated SVD (rank `dim`) of the user x item click matrix, rows damped by n_u^-row_pow,
    columns by n_i^-col_pow (Phase 1 recipe), item vector = V * sqrt(s), then L2-normalised.
  * user taste = normalised mean of the vectors of the items the user clicked (from the history only, so new
    users work and nothing per-user is stored).
  * candidates: the user's recent / repeated clicks, co-click neighbours of the last clicks, taste-kNN (dense dot
    product over all items; fine to ~1e5 items), popular filler; plus `k_new` new items once observe() was called.
  * scorer: GBDT on Phase 1 slate rows (toolkit.gbdt, lib "auto" = catboost-gpu -> xgboost-gpu -> lightgbm-cpu).
    heads="binary": p(click). heads="typed": one multiclass GBDT over the response types present in the training
    labels (Phase 1 mapping: clicked -> play, shown-not-clicked -> skip; replay_mode="history" also maps a click on
    an item already in the user's history to replay).
    Leak-free: GBDT rows come from the last `train_days` of the fit window; their item vectors are fitted on clicks
    BEFORE that window, every count feature is as-of (strictly earlier timestamps), and the per-event histories are
    rebuilt as-of from the click log and the earlier slates. After training, vectors and counts are refitted on the
    whole window for inference (known drift).
  * extra feature groups (cfg `extra`, each gated with toolkit/valid.py, see README): "whole" (whole-history
    aggregates), "time", "skip", "session", "replay".
  * new items (ids >= n_items, or items with no training clicks / impressions): NewItemScorer, a logistic model on
    recent-window popularity, fold-in taste affinity (mean taste of the item's recent players), co-play with the
    user's history items and an optional metadata kNN hook, fitted in fit() by treating every item as new.
  * policy: objective None (v1: argmax p * (1 - rival_w * rival_p)), "accept_rate", "play_value", "choice_share";
    optional reserve_new share of offers for new items.
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from dataclasses import dataclass

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path and not os.path.isdir(os.path.join(_HERE, "toolkit")):
    sys.path.insert(0, _ROOT)       # in the repo only; a venue bundle carries toolkit/ next to this file

F32 = np.float32
HL = 20          # Phase 1 histories hold the last 20 clicks; v1 features use the last HL clicks
LONG = 256       # whole-history features: up to the last LONG clicks ...
LONG_NEG = 512   # ... and the last LONG_NEG negatives
DAY = 86400
SESSION_GAP = 1800
SHOWN, PLAY, REPLAY, SKIP = 0, 1, 2, 3
TYPE_NAMES = {SHOWN: "none", PLAY: "play", REPLAY: "replay", SKIP: "skip"}


def _log(*a):
    print("[offer]", *a, file=sys.stderr, flush=True)


def _is_pos(r):
    return (np.asarray(r) == PLAY) | (np.asarray(r) == REPLAY)


# ----------------------------------------------------------------------------------------------- data


@dataclass
class Rows:
    """Phase 1 slate data with dense int ids. Row level: one shown item. Event level: one slate + its history.
    etype (optional, row level): typed response code (0 shown / 1 play / 2 replay / 3 skip); None = from clicked."""
    event: np.ndarray        # (n_rows,) event index into ev_*
    item: np.ndarray         # (n_rows,)
    clicked: np.ndarray      # (n_rows,) int8, -1 = unknown label
    ev_user: np.ndarray      # (n_ev,)
    ev_ts: np.ndarray        # (n_ev,) int64
    hist_ptr: np.ndarray     # (n_ev + 1,) offsets into hist_item / hist_ts (clicks before the event, oldest first)
    hist_item: np.ndarray
    hist_ts: np.ndarray
    n_users: int
    n_items: int
    etype: np.ndarray | None = None

    def history(self, e):
        a, b = self.hist_ptr[e], self.hist_ptr[e + 1]
        return self.hist_item[a:b], self.hist_ts[a:b]

    def subset_events(self, keep_ev: np.ndarray) -> "Rows":
        keep_ev = np.asarray(keep_ev)
        mask = np.zeros(len(self.ev_ts), bool)
        mask[keep_ev] = True
        new = np.full(len(self.ev_ts), -1, np.int64)
        evs = np.flatnonzero(mask)
        new[evs] = np.arange(len(evs))
        r = mask[self.event]
        lens = np.diff(self.hist_ptr)[evs]
        ptr = np.r_[0, np.cumsum(lens)]
        idx = np.concatenate([np.arange(self.hist_ptr[e], self.hist_ptr[e + 1]) for e in evs]) if len(evs) else np.zeros(0, int)
        return Rows(new[self.event[r]], self.item[r], self.clicked[r], self.ev_user[evs], self.ev_ts[evs], ptr,
                    self.hist_item[idx], self.hist_ts[idx], self.n_users, self.n_items,
                    None if self.etype is None else self.etype[r])


@dataclass
class Loaded:
    rows: list            # one Rows per input file, sharing id maps
    user_ids: np.ndarray  # dense int -> original string id
    item_ids: np.ndarray


def load_phase1(paths, labels: dict | None = None) -> Loaded:
    """Read Phase 1 CSVs (rowid,event_id,user_id,item_id,timestamp,...,history_item_ids,history_timestamps[,clicked]).
    `labels` maps a path to a csv with rowid,clicked (for label-free files). Ids are factorised jointly."""
    import polars as pl
    dfs = []
    for p in paths:
        df = pl.read_csv(p, infer_schema=False)
        if "clicked" not in df.columns:
            if labels and p in labels:
                lab = pl.read_csv(labels[p], infer_schema=False).select("rowid", "clicked")
                df = df.join(lab, on="rowid", how="left")
            else:
                df = df.with_columns(pl.lit("-1").alias("clicked"))
        dfs.append(df.select("event_id", "user_id", "item_id", "timestamp", "history_item_ids", "history_timestamps",
                             "clicked"))
    ev_tabs = [d.group_by("event_id", maintain_order=True).first().with_columns(
        pl.col("history_item_ids").str.extract_all(r'"([^"]*)"').list.eval(pl.element().str.strip_chars('"')).alias("_hi"),
        pl.col("history_timestamps").str.extract_all(r"\d+").cast(pl.List(pl.Int64)).alias("_ht")) for d in dfs]
    all_items = pl.concat([pl.concat([d["item_id"] for d in dfs]),
                           pl.concat([e["_hi"].explode().drop_nulls() for e in ev_tabs])]).unique().sort()
    all_users = pl.concat([d["user_id"] for d in dfs]).unique().sort()
    imap = {s: i for i, s in enumerate(all_items.to_list())}
    umap = {s: i for i, s in enumerate(all_users.to_list())}
    out = []
    for d, e in zip(dfs, ev_tabs):
        emap = {s: i for i, s in enumerate(e["event_id"].to_list())}
        hi = e["_hi"].to_list()
        ht = e["_ht"].to_list()
        lens = np.array([len(x) for x in hi], np.int64)
        ptr = np.r_[0, np.cumsum(lens)]
        flat_i = np.array([imap[s] for x in hi for s in x], np.int64)
        flat_t = np.array([t for x in ht for t in x], np.int64)
        out.append(Rows(
            event=np.array([emap[s] for s in d["event_id"].to_list()], np.int64),
            item=np.array([imap[s] for s in d["item_id"].to_list()], np.int64),
            clicked=d["clicked"].cast(pl.Int8).to_numpy(),
            ev_user=np.array([umap[s] for s in e["user_id"].to_list()], np.int64),
            ev_ts=e["timestamp"].cast(pl.Int64).to_numpy(),
            hist_ptr=ptr, hist_item=flat_i, hist_ts=flat_t,
            n_users=len(umap), n_items=len(imap)))
    return Loaded(out, np.array(all_users.to_list()), np.array(all_items.to_list()))


def click_log(rows: Rows):
    """All (user, item, ts) clicks visible in the data: the clicked rows plus every history entry (which also
    reveals clicks from before the data window). Deduplicated, sorted by time."""
    c = rows.clicked == 1
    u1, i1, t1 = rows.ev_user[rows.event[c]], rows.item[c], rows.ev_ts[rows.event[c]]
    lens = np.diff(rows.hist_ptr)
    u2 = np.repeat(rows.ev_user, lens)
    u = np.r_[u1, u2]; i = np.r_[i1, rows.hist_item]; t = np.r_[t1, rows.hist_ts]
    key = np.stack([u, i, t], 1)
    key = np.unique(key, axis=0)
    o = np.argsort(key[:, 2], kind="stable")
    return key[o, 0], key[o, 1], key[o, 2]


def neg_log(rows: Rows):
    """Shown-not-clicked impressions (user, item, ts, code): code 3 (skip) where etype says so, else 0."""
    m = rows.clicked == 0
    code = np.full(int(m.sum()), SHOWN, np.int64)
    if rows.etype is not None:
        code = np.where(rows.etype[m] == SKIP, SKIP, SHOWN)
    return rows.ev_user[rows.event[m]], rows.item[m], rows.ev_ts[rows.event[m]], code


def logs_from_rows(fit_rows: Rows, query_rows: Rows | None = None):
    """(clicks, negatives) logs as (user, item, ts, code) for HistBatch.from_logs / histories_from_logs: clicks and
    shown-not-clicked impressions of the labelled `fit_rows`, plus the history field of `query_rows` (its labels are
    NOT used, so held-out events can be queried leak-free)."""
    cu, ci, ct = click_log(fit_rows)
    if query_rows is not None:
        lens = np.diff(query_rows.hist_ptr)
        k = np.unique(np.stack([np.r_[cu, np.repeat(query_rows.ev_user, lens)], np.r_[ci, query_rows.hist_item],
                                np.r_[ct, query_rows.hist_ts]], 1), axis=0)
        cu, ci, ct = k[:, 0], k[:, 1], k[:, 2]
    return (cu, ci, ct, np.full(len(cu), PLAY, np.int64)), neg_log(fit_rows)


def histories_from_rows(rows: Rows, events=None, with_negatives=False):
    """Interface-format histories for the given events: the as-of click history (response 1); optionally the
    user's earlier shown-not-clicked items from `rows` itself (response 0, strictly earlier timestamps)."""
    events = np.arange(len(rows.ev_ts)) if events is None else np.asarray(events)
    neg = {}
    if with_negatives:
        nr = rows.clicked == 0
        for e, it in zip(rows.event[nr], rows.item[nr]):
            neg.setdefault(int(rows.ev_user[e]), []).append((int(it), int(rows.ev_ts[e]), 0))
    out = []
    for e in events:
        hi, ht = rows.history(e)
        h = [(int(a), int(b), 1) for a, b in zip(hi, ht)]
        if with_negatives:
            t0 = rows.ev_ts[e]
            h += [x for x in neg.get(int(rows.ev_user[e]), []) if x[1] < t0]
            h.sort(key=lambda x: x[1])
        out.append(h)
    return out


# ----------------------------------------------------------------------------------------------- long histories


@dataclass
class HistBatch:
    """Padded as-of histories: the last LONG clicks (C, times CT, codes CR) and the last LONG_NEG negatives
    (N, NT, NR), oldest..newest, left-padded with -1 (times / codes 0 on padding)."""
    C: np.ndarray
    CT: np.ndarray
    CR: np.ndarray
    N: np.ndarray
    NT: np.ndarray
    NR: np.ndarray

    def __len__(self):
        return len(self.C)

    def take(self, idx):
        return HistBatch(*(getattr(self, f)[idx] for f in ("C", "CT", "CR", "N", "NT", "NR")))

    @property
    def H(self):
        return self.C[:, -HL:]

    @staticmethod
    def from_histories(histories, n_items=None, cap=LONG, cap_neg=LONG_NEG):
        """Interface histories -> HistBatch. Items outside 0..n_items-1 are dropped (unknown to the item tables)."""
        from itertools import chain
        n = len(histories)
        lens = np.fromiter((len(h) for h in histories), np.int64, count=n)
        a = np.fromiter(chain.from_iterable(chain.from_iterable(histories)), np.int64, count=3 * int(lens.sum()))
        a = a.reshape(-1, 3)
        row = np.repeat(np.arange(n, dtype=np.int64), lens)
        if n_items is not None:
            keep = (a[:, 0] >= 0) & (a[:, 0] < n_items)
            a, row = a[keep], row[keep]
        pos = (a[:, 2] == PLAY) | (a[:, 2] == REPLAY)
        t_q = np.full(n, (int(a[:, 1].max()) + 1) if len(a) else 1, np.int64)   # "now" after every entry
        return HistBatch.from_logs((row[pos], a[pos, 0], a[pos, 1], a[pos, 2]),
                                   (row[~pos], a[~pos, 0], a[~pos, 1], a[~pos, 2]),
                                   np.arange(n, dtype=np.int64), t_q, cap, cap_neg)

    @staticmethod
    def from_logs(clicks, negs, ev_user, ev_ts, cap=LONG, cap_neg=LONG_NEG):
        """Vectorised as-of histories for events (ev_user, ev_ts): entries with ts strictly < ev_ts.
        clicks / negs = (user, item, ts, code) arrays."""
        def win(log, cap_, min_w):
            """Width = min(cap_, longest as-of history), at least min_w (consumers slice the last HL / 4 HL)."""
            u, i, t, r = (np.asarray(x, np.int64) for x in log)
            n = len(ev_user)
            if len(u) == 0 or n == 0:
                w = min(cap_, min_w)
                return np.full((n, w), -1, np.int64), np.zeros((n, w), np.int64), np.zeros((n, w), np.int8)
            tmin = min(t.min(), np.min(ev_ts)) - 1
            scale = int(max(t.max(), np.max(ev_ts)) - tmin + 2)
            o = np.lexsort((t, u))
            key = u[o] * scale + (t[o] - tmin)
            lo = np.searchsorted(key, np.asarray(ev_user, np.int64) * scale, side="left")
            hi = np.searchsorted(key, np.asarray(ev_user, np.int64) * scale + (np.asarray(ev_ts, np.int64) - tmin), side="left")
            cap_ = min(cap_, max(int((hi - lo).max()), min_w))
            I = np.full((n, cap_), -1, np.int64); T = np.zeros((n, cap_), np.int64); R = np.zeros((n, cap_), np.int8)
            pos = hi[:, None] - cap_ + np.arange(cap_)[None, :]
            ok = pos >= lo[:, None]
            src = o[np.maximum(pos, 0)]
            I[ok], T[ok], R[ok] = i[src[ok]], t[src[ok]], r[src[ok]]
            return I, T, R
        return HistBatch(*win(clicks, cap, min(cap, HL)), *win(negs, cap_neg, min(cap_neg, 4 * HL)))


def histories_from_logs(clicks, negs, ev_user, ev_ts):
    """Interface-format histories (list of (item, ts, code), oldest first, strictly before ev_ts) from logs."""
    hb = HistBatch.from_logs(clicks, negs, ev_user, ev_ts)
    out = []
    for r in range(len(hb)):
        c = hb.C[r] >= 0
        ng = hb.N[r] >= 0
        h = list(zip(hb.C[r][c].tolist(), hb.CT[r][c].tolist(), hb.CR[r][c].tolist())) + \
            list(zip(hb.N[r][ng].tolist(), hb.NT[r][ng].tolist(), hb.NR[r][ng].tolist()))
        h.sort(key=lambda x: x[1])
        out.append(h)
    return out


# ----------------------------------------------------------------------------------------------- pieces


def asof_count(key_ev, t_ev, key_q, t_q):
    """For each query (key, t): number of events with the same key and timestamp strictly < t. Any int timestamps."""
    key_ev = np.asarray(key_ev, np.int64); key_q = np.asarray(key_q, np.int64)
    t_ev = np.asarray(t_ev, np.int64); t_q = np.asarray(t_q, np.int64)
    if len(key_ev) == 0:
        return np.zeros(len(key_q), np.int64)
    tmin = min(t_ev.min(), t_q.min())
    scale = int(max(t_ev.max(), t_q.max()) - tmin + 2)
    assert (max(key_ev.max(), key_q.max()) + 1) * scale < 2 ** 62, "asof_count: key x time range overflows int64"
    ke = np.sort(key_ev * scale + (t_ev - tmin))
    lo = np.searchsorted(ke, key_q * scale, side="left")
    return np.searchsorted(ke, key_q * scale + (t_q - tmin), side="left") - lo


def item_vectors(u, i, n_users, n_items, dim=12, row_pow=0.5, col_pow=0.5, seed=0, log_counts=False):
    """Truncated SVD of the binary user x item click matrix, rows damped by n_u^-row_pow and columns by
    n_i^-col_pow -> (n_items, dim) unit vectors (zero rows for items without clicks).
    log_counts: cell weight 1 + log(n_ui clicks) instead of 1 (Phase 1 build_ft.py)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds
    X = sp.csr_matrix((np.ones(len(u), np.float64), (u, i)), shape=(n_users, n_items))
    X.sum_duplicates()
    X.data[:] = 1.0 + np.log(X.data) if log_counts else 1.0   # the constructor summed duplicates into counts
    rn = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1 / np.power(np.maximum(rn, 1), row_pow)) @ X
    cn = np.asarray(X.sum(0)).ravel()
    X = X @ sp.diags(1 / np.power(np.maximum(cn, 1e-9), col_pow))
    k = max(1, min(dim, min(X.shape) - 1))
    if X.nnz <= k:                       # (almost) no clicks in the window: no taste vectors, never crash
        _log(f"item_vectors: only {X.nnz} clicks; returning zero vectors")
        return np.zeros((n_items, dim), F32)
    try:
        _, s, vt = svds(X, k=k, random_state=seed)
    except Exception as e:               # ARPACK can fail on degenerate tiny matrices
        _log(f"item_vectors: svds failed ({type(e).__name__}: {str(e)[:80]}); dense SVD fallback")
        _, s, vt = np.linalg.svd(X.toarray(), full_matrices=False)
        s, vt = s[:k], vt[:k]
    if vt.shape[0] < dim:
        vt = np.r_[vt, np.zeros((dim - vt.shape[0], vt.shape[1]))]
        s = np.r_[s, np.zeros(dim - len(s))]
    V = vt.T * np.sqrt(s)
    nrm = np.linalg.norm(V, axis=1, keepdims=True)
    return np.where(nrm > 1e-9, V / np.maximum(nrm, 1e-12), 0).astype(F32)


# ---------------------------------------------------------------- #69: Phase 1 two-pass vectors
# SVD init (K 14, log counts, row 0.4 / col 0.35) -> within-slate softmax fine-tune with a no-click option
# (port of phase1/softmax_ft.finetune) -> centre, top-8 PCA, unit length (phase1/pipeline.py SPH).
# Phase 2 differences: open-ended ids, slates of any size (padded with -1), several clicks per slate, slates
# without a click, users without history (their query is 0, so only the item biases see those slates).

class Slates:
    """Training slates for the fine-tune. cand (n, K) item ids padded with -1; pos (n,) index of the chosen item,
    K = the no-click option; hist (n, hl) clicks before the slate, oldest first, padded with -1 on the left;
    user, ts (n,) of the slate. A slate with c clicks gives c examples: each click against the unclicked items."""

    def __init__(self, cand, pos, hist, user, ts):
        self.cand, self.pos, self.hist, self.user, self.ts = cand, pos, hist, user, ts

    def __len__(self):
        return len(self.pos)

    def subset(self, m):
        return Slates(self.cand[m], self.pos[m], self.hist[m], self.user[m], self.ts[m])


def slates_from_rows(rows: Rows, hl=HL, max_k=64, no_click=True):
    """Labelled events of rows -> Slates (history = rows.history, i.e. clicks strictly before the event)."""
    lab = rows.clicked >= 0
    ev, it, y = rows.event[lab], rows.item[lab], rows.clicked[lab] > 0
    o = np.lexsort((np.arange(len(ev)), ev))
    ev, it, y = ev[o], it[o], y[o]
    if not len(ev):
        z = np.zeros((0, 1), np.int64)
        return Slates(z, np.zeros(0, np.int64), np.zeros((0, hl), np.int64), np.zeros(0, np.int64), np.zeros(0, np.int64))
    ue, start, size = np.unique(ev, return_index=True, return_counts=True)
    K = int(min(size.max(), max_k))
    slot = np.arange(len(ev)) - np.repeat(start, size)
    keep = slot < K                                  # oversized slates: first max_k shown items
    C = np.full((len(ue), K), -1, np.int64)
    Y = np.zeros((len(ue), K), bool)
    r = np.repeat(np.arange(len(ue)), size)
    C[r[keep], slot[keep]] = it[keep]
    Y[r[keep], slot[keep]] = y[keep]
    # histories: last hl clicks before each event
    a, b = rows.hist_ptr[ue], rows.hist_ptr[ue + 1]
    n_h = np.minimum(b - a, hl)
    Hh = np.full((len(ue), hl), -1, np.int64)
    hr = np.repeat(np.arange(len(ue)), n_h)
    hc = np.arange(n_h.sum()) - np.repeat(np.cumsum(n_h) - n_h, n_h)          # 0 .. n_h-1
    Hh[hr, hl - n_h[hr] + hc] = rows.hist_item[np.repeat(b - n_h, n_h) + hc]
    # one example per click (other clicks masked out), plus one no-click example per clickless slate
    nclk = Y.sum(1)
    er, ec = np.nonzero(Y)
    Cx = C[er].copy()
    Cx[Y[er] & (np.arange(K)[None, :] != ec[:, None])] = -1
    ex = [(Cx, ec.astype(np.int64), er)]
    if no_click:
        e0 = np.flatnonzero(nclk == 0)
        ex.append((C[e0], np.full(len(e0), K, np.int64), e0))
    cand = np.concatenate([x[0] for x in ex])
    pos = np.concatenate([x[1] for x in ex])
    src = np.concatenate([x[2] for x in ex])
    return Slates(cand, pos, Hh[src], rows.ev_user[ue][src], rows.ev_ts[ue][src])


def _scatter_rows(idx, vals, n):
    """Sum rows of vals (m, d) into (n, d) by idx (dtype of vals)."""
    out = np.empty((n, vals.shape[1]), vals.dtype)
    for j in range(vals.shape[1]):
        out[:, j] = np.bincount(idx, weights=vals[:, j], minlength=n)
    return out


def slate_loss_grad(V, b, b0, C, h, pos, reg=0.0):
    """Mean within-slate softmax NLL of one batch and its gradients (gV, gb, gb0).
    z_j = mean_h(V[h]) . V[j] + b[j] over the shown items (C >= 0), z_none = b0; pos K = no click."""
    B, K = C.shape
    NI = len(V)
    okc, ok = C >= 0, h >= 0
    Cc, hc = np.maximum(C, 0), np.maximum(h, 0)
    cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(V.dtype)
    q = (V[hc] * ok[..., None]).sum(1) / cnt                           # B x d (0 without history)
    Vc = V[Cc]                                                         # B x K x d
    z = np.where(okc, np.einsum("bd,bkd->bk", q, Vc) + b[Cc], -np.inf)
    z = np.concatenate([z, np.broadcast_to(np.asarray(b0, V.dtype).reshape(1, 1), (B, 1))], 1)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(1, keepdims=True)
    loss = -np.log(p[np.arange(B), pos] + 1e-12).sum() / B
    g = p
    g[np.arange(B), pos] -= 1
    g /= B
    gs = g[:, :K] * okc                                                # padded slots carry no gradient
    gq = np.einsum("bk,bkd->bd", gs, Vc)
    cf, hf = Cc[okc], hc[ok]
    gV = _scatter_rows(cf, (gs[..., None] * q[:, None, :])[okc], NI)
    gV += _scatter_rows(hf, np.repeat(gq / cnt, ok.sum(1), axis=0), NI)
    if reg:
        gV += (reg / B) * V * np.bincount(np.concatenate([cf, hf]), minlength=NI)[:, None]
    gb = np.bincount(cf, weights=gs[okc], minlength=NI)
    return loss, gV.astype(V.dtype), gb.astype(V.dtype), np.array([g[:, K].sum()], V.dtype)


def finetune_slates(V0, sl: Slates, epochs=8, batch=None, lr=0.003, reg=1e-4, scale=3.0, seed=0, log=None):
    """Within-slate softmax fine-tune of item vectors (phase1/softmax_ft.finetune with padding + no-click), Adam.
    batch None: about 50 steps an epoch, 256 .. 20,000 (Phase 1 used 20,000 on millions of slates; on tens of
    thousands that is 2 steps an epoch and the vectors barely move). Returns (V, b, b0, last epoch mean loss)."""
    log = log or _log
    batch = int(np.clip(len(sl) // 50, 256, 20_000)) if batch is None else int(batch)
    rng = np.random.default_rng(seed)
    V = (V0 * scale).astype(F32).copy()
    b = np.zeros(len(V), F32)
    b0 = np.zeros(1, F32)
    params = [V, b, b0]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    t, n = 0, len(sl)
    loss = float("nan")
    for ep in range(epochs):
        order = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            r = order[s:s + batch]
            lb, *grads = slate_loss_grad(V, b, b0, sl.cand[r], sl.hist[r], sl.pos[r], reg)
            tot += lb * len(r)
            t += 1
            a = lr * np.sqrt(1 - 0.999 ** t) / (1 - 0.9 ** t)
            for p_, g_, ma, va in zip(params, grads, m1, m2):
                ma *= 0.9; ma += 0.1 * g_
                va *= 0.999; va += 0.001 * g_ * g_
                p_ -= a * ma / (np.sqrt(va) + 1e-8)
        loss = tot / max(n, 1)
        log(f"  softmax-ft epoch {ep + 1}/{epochs}: loss {loss:.4f} ({n:,} examples)")
    return V, b, float(b0[0]), loss


def sphere_project(V, d=8):
    """Centre the item vectors (items that have one), keep the top-d principal components, unit length.
    Returns (n_items, d) and the normalised singular-value spectrum of the centred vectors (for the spectrum check)."""
    has = np.linalg.norm(V, axis=1) > 1e-9
    out = np.zeros((len(V), d), F32)
    if has.sum() <= 1:
        return out, np.zeros(0)
    Vc = V[has] - V[has].mean(0)
    _, s, wt = np.linalg.svd(Vc.astype(np.float64), full_matrices=False)
    k = min(d, wt.shape[0])
    Vs = Vc @ wt[:k].T
    out[has, :k] = Vs / np.maximum(np.linalg.norm(Vs, axis=1, keepdims=True), 1e-9)
    return out, s / max(s.sum(), 1e-12)


def two_pass_vectors(cu, ci, n_users, n_items, sl: Slates, mode="sphere", k_svd=14, row_pow=0.4, col_pow=0.35,
                     epochs=8, lr=0.003, reg=1e-4, sph_dim=8, seed=0):
    """#69 item vectors from clicks (cu, ci) and training slates sl (already cut to the window).
    mode 'ft': fine-tuned, unit length (k_svd dims); 'sphere': fine-tuned, centred, top sph_dim PCs, unit length.
    Too few slates: the SVD init is returned as-is (projected for 'sphere'). Returns (V, info)."""
    V0 = item_vectors(cu, ci, n_users, n_items, k_svd, row_pow, col_pow, seed, log_counts=True)
    info = {"n_slates": len(sl)}
    V = V0
    if len(sl) >= 50 and np.abs(V0).sum() > 0:
        V, _, _, loss = finetune_slates(V0, sl, epochs=epochs, lr=lr, reg=reg, seed=seed)
        info["ft_loss"] = float(loss)
        V[np.linalg.norm(V0, axis=1) <= 1e-9] = 0    # items never clicked keep no vector (cold items -> NewItemScorer)
    else:
        _log(f"two_pass_vectors: {len(sl)} slates, skipping the fine-tune")
    if mode == "sphere":
        V, spec = sphere_project(V, sph_dim)
        info["spectrum"] = [round(float(x), 4) for x in spec[:16]]
        _log(f"two_pass_vectors: spectrum (share of singular-value mass) {info['spectrum']}")
        return V, info
    return _unit(V).astype(F32) * (np.linalg.norm(V, axis=1, keepdims=True) > 1e-9), info


def coclick(u, i, n_users, n_items, top=20):
    """Item-item co-click (same user) counts, binary per user. Returns (sorted pair keys a*n_items+b, counts) and
    each item's top neighbours by count / sqrt(n_a n_b) (n_items, top), -1 padded."""
    import scipy.sparse as sp
    X = sp.csr_matrix((np.ones(len(u), F32), (u, i)), shape=(n_users, n_items))
    X.data[:] = 1.0
    C = (X.T @ X).tocsr()
    C.setdiag(0); C.eliminate_zeros()
    C.sort_indices()
    rows = np.repeat(np.arange(n_items, dtype=np.int64), np.diff(C.indptr))
    keys = rows * n_items + C.indices.astype(np.int64)
    n = np.asarray(X.sum(0)).ravel()
    nb = np.full((n_items, top), -1, np.int64)
    for a in range(n_items):
        s, e = C.indptr[a], C.indptr[a + 1]
        if s == e:
            continue
        idx = C.indices[s:e]
        w = C.data[s:e] / np.sqrt(n[a] * n[idx])
        sel = np.argsort(-w, kind="stable")[:top]
        nb[a, :len(sel)] = idx[sel]
    return keys, C.data.astype(F32), nb


DENSE_PAIRS = 25_000_000     # co-click lookups use a dense n_items^2 float32 table up to this size (100 MB)


def _cooc_lookup(st, q):
    """Co-click count for pair keys q = a * n_items + b. Dense table (built lazily, not pickled) for small
    catalogues, binary search otherwise."""
    ni = st["n_items"]
    if ni * ni <= DENSE_PAIRS:
        D = st.get("_cooc_dense")
        if D is None:
            D = np.zeros(ni * ni, F32)
            D[st["cooc_keys"]] = st["cooc_val"]
            st["_cooc_dense"] = D
        return D[q]
    return _pair_lookup(st["cooc_keys"], st["cooc_val"], q)


def _pair_lookup(keys, vals, q):
    """vals[keys == q] (0 where absent); keys sorted int64."""
    if len(keys) == 0:
        return np.zeros(q.shape, F32)
    pos = np.minimum(np.searchsorted(keys, q.ravel()), len(keys) - 1)
    hit = keys[pos] == q.ravel()
    return np.where(hit, vals[pos], 0).astype(F32).reshape(q.shape)


def pad_histories(histories, cap=HL, use_neg=False):
    """Interface histories -> (n, cap) last clicked item ids (oldest..newest, -1 left-padded),
    plus (n, cap_neg) shown-not-chosen items when use_neg. Responses 1 and 2 count as clicks."""
    n = len(histories)
    H = np.full((n, cap), -1, np.int64)
    N = np.full((n, 4 * cap), -1, np.int64) if use_neg else None
    for r, h in enumerate(histories):
        if not h:
            continue
        hs = sorted(h, key=lambda x: x[1]) if any(h[j][1] > h[j + 1][1] for j in range(len(h) - 1)) else h
        c = [x[0] for x in hs if x[2] in (PLAY, REPLAY)][-cap:]
        if c:
            H[r, cap - len(c):] = c
        if use_neg:
            ng = [x[0] for x in hs if x[2] not in (PLAY, REPLAY)][-4 * cap:]
            if ng:
                N[r, 4 * cap - len(ng):] = ng
    return H, N


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _logreg(X, y, l2=1.0, iters=30):
    """Plain L2 logistic regression (Newton). Returns weights with the bias last."""
    X1 = np.c_[X, np.ones(len(X))]
    w = np.zeros(X1.shape[1])
    R = l2 * np.eye(X1.shape[1]); R[-1, -1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X1 @ w, -30, 30)))
        g = X1.T @ (p - y) + R @ w
        Hm = (X1 * (p * (1 - p))[:, None]).T @ X1 + R + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(Hm, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


# ----------------------------------------------------------------------------------------------- new items

NEW_FEATURES = ["new_pop", "new_ctr", "new_aff", "new_coplay", "new_support", "new_meta"]


class NewItemScorer:
    """Scores items the GBDT has never seen from a recent log (released responses):
    recent-window popularity and smoothed play rate, fold-in affinity (user taste . mean taste of the item's recent
    players), co-play with the user's history items, support (number of recent players) and an optional metadata
    kNN hook `meta(items) -> (len, d) vectors` (cosine between the candidate and the user's mean history vector).
    The logistic weights are fitted by OfferModel.fit() with every training item treated as new."""

    def __init__(self, window_days=2.0, meta=None, meta_w=1.0):
        self.window, self.meta, self.meta_w = window_days * DAY, meta, meta_w
        self.w = None          # logistic weights over standardised NEW_FEATURES[:5] (+ meta if fitted with it), bias last
        self.mu = self.sd = None
        self.state = None

    # ------------------------------------------------------------- state from a log
    @staticmethod
    def build(log, t_now, window, V, user_hist, user_taste, n_known):
        """log = (user, item, ts, code) arrays. user_hist(u) -> array of the user's older clicked items;
        user_taste (n_users, d) unit tastes (zero = unknown). Items >= n_known are new."""
        u, i, t, r = (np.asarray(x, np.int64) for x in log)
        n_all = int(max(n_known, (i.max() + 1) if len(i) else 0))
        m = (t >= t_now - window) & (t <= t_now)
        pos = m & _is_pos(r)
        pop = np.bincount(i[pos], minlength=n_all).astype(F32)
        imp = np.bincount(i[m], minlength=n_all).astype(F32)
        # player tastes: stored taste, else the mean vector of the user's known-item plays in the log
        players = np.unique(np.stack([u[pos], i[pos]], 1), axis=0) if pos.any() else np.zeros((0, 2), np.int64)
        d = V.shape[1]
        allp = _is_pos(r) & (t <= t_now)                           # every play in the log up to now, by user
        o = np.argsort(u[allp], kind="stable")
        pu, pi = u[allp][o], i[allp][o]
        vx = np.zeros((n_all, d), F32)
        nplay = np.zeros(n_all, F32)
        keys_l = []
        ub = np.r_[0, np.flatnonzero(np.diff(players[:, 0])) + 1, len(players)]   # players sorted by user
        for a, b in zip(ub[:-1], ub[1:]):
            if a == b:
                continue
            uu = int(players[a, 0])
            own = pi[np.searchsorted(pu, uu, "left"):np.searchsorted(pu, uu, "right")]
            q = user_taste[uu] if 0 <= uu < len(user_taste) else np.zeros(d, F32)
            if not np.any(q):
                kn = own[own < n_known]
                q = _unit(V[kn].sum(0)) if len(kn) else np.zeros(d, F32)
            xs = players[a:b, 1]
            vx[xs] += q
            nplay[xs] += 1
            h = np.unique(np.r_[user_hist(uu), own])
            kk = (xs[:, None] * n_all + h[None, :])[xs[:, None] != h[None, :]]
            keys_l.append(kk)
        vx = _unit(vx).astype(F32)
        if keys_l:
            keys, cnt = np.unique(np.concatenate(keys_l), return_counts=True)
        else:
            keys, cnt = np.zeros(0, np.int64), np.zeros(0)
        return dict(pop=pop, imp=imp, vx=vx, nplay=nplay, keys=keys, cnt=cnt.astype(F32), n_all=n_all,
                    g=float((pop.sum() + 1) / (imp.sum() + 10)))

    def features(self, st, q, Hc, cand):
        """q (n, d) user taste, Hc (n, L) click history (-1 pad), cand (n, k) item ids (< n_all) -> (n*k, 6)."""
        n, k = cand.shape
        cs = np.clip(cand, 0, st["n_all"] - 1)
        pop, imp, nplay = st["pop"][cs], st["imp"][cs], st["nplay"][cs]
        f = np.zeros((n, k, len(NEW_FEATURES)), F32)
        f[..., 0] = np.log1p(pop)
        f[..., 1] = (pop + 5 * st["g"]) / (imp + 5)
        f[..., 2] = np.einsum("nd,nkd->nk", q, st["vx"][cs])
        okh = Hc >= 0
        L = np.maximum(okh.sum(1), 1).astype(F32)
        pk = cs[:, :, None].astype(np.int64) * st["n_all"] + np.maximum(Hc, 0)[:, None, :]
        cop = (_pair_lookup(st["keys"], st["cnt"], pk) * okh[:, None, :]).sum(2)
        f[..., 3] = cop / np.sqrt(nplay + 1) / np.sqrt(L)[:, None]
        f[..., 4] = np.log1p(nplay)
        if self.meta is not None:
            hm = self.meta(np.maximum(Hc, 0).ravel()).reshape(n, Hc.shape[1], -1) * okh[..., None]
            f[..., 5] = np.einsum("nd,nkd->nk", _unit(hm.sum(1)), _unit(self.meta(cs.ravel()).reshape(n, k, -1)))
        return f.reshape(n * k, -1)

    def fit_weights(self, F, y, l2=1.0):
        use = 6 if (self.meta is not None) else 5
        self.mu, self.sd = F[:, :use].mean(0), F[:, :use].std(0) + 1e-6
        self.w = _logreg((F[:, :use] - self.mu) / self.sd, y.astype(float), l2)
        return self

    def logit(self, F):
        use = len(self.mu)
        z = ((F[:, :use] - self.mu) / self.sd) @ self.w[:-1] + self.w[-1]
        if use == 5 and self.meta is not None:
            z = z + self.meta_w * F[:, 5]
        return z


# ----------------------------------------------------------------------------------------------- model

FEATURES = ["aff_mean", "aff_max", "aff_last", "aff_recent3", "aff_rank", "in_hist", "clicks_ago", "hist_len",
            "hist_uniq", "cooc_sum", "cooc_norm", "item_clk_share", "item_imp_share", "item_ctr", "item_has_vec"]
NEG_FEATURES = ["neg_cnt", "aff_neg"]
GROUPS = {
    "whole": ["aff_all", "n_clk_all", "in_hist_all", "cooc_all"],
    "time": ["item_age", "user_span", "user_rate"],
    "skip": ["user_skip_rate", "user_noclick_rate", "cand_neg_cnt", "aff_neg_all"],
    "session": ["sess_len", "cand_in_sess"],
    "replay": ["user_replay_share", "item_replay_share"],
}
# Default = the v1 feature set. "whole" and "skip" passed the AUC gates but not a decision-metric check (README
# section 4/6); they are opt-in (extra=("whole", "skip")) until a seed-bagged paired chosen-rate gate passes.
EXTRA_DEFAULT = ()


class OfferModel:
    def __init__(self, dim=12, row_pow=0.5, col_pow=0.5, train_days=3.0, val_days=1.0, use_neg=False,
                 gbdt_params=None, k_recent=10, k_cooc=10, prior_n=20.0, seed=0, device="gpu", max_rounds=3000,
                 lib="auto", extra=EXTRA_DEFAULT, heads="binary", replay_mode="strict", new_items=True,
                 new_window_days=2.0, k_new=5, meta=None, early_stop=100, shuffle_groups=(), n_seeds=1, vectors="svd",
                 ft=None):
        """n_seeds: seed bag of the GBDT (seeds seed .. seed+n_seeds-1, same rows); scores average the raw margins.
        vectors: 'svd' (default: dim / row_pow / col_pow binary SVD), 'ft' or 'sphere' (#69 two-pass recipe,
        two_pass_vectors; ft = its keyword overrides, e.g. dict(epochs=8, sph_dim=8))."""
        assert vectors in ("svd", "ft", "sphere"), vectors
        self.cfg = dict(dim=dim, row_pow=row_pow, col_pow=col_pow, train_days=train_days, val_days=val_days,
                        use_neg=use_neg, k_recent=k_recent, k_cooc=k_cooc, prior_n=prior_n, seed=seed, n_seeds=n_seeds,
                        extra=tuple(extra), heads=heads, replay_mode=replay_mode, new_items=new_items,
                        new_window_days=new_window_days, k_new=k_new, early_stop=early_stop,
                        shuffle_groups=tuple(shuffle_groups), vectors=vectors, ft=dict(ft or {}))
        assert heads in ("binary", "typed") and replay_mode in ("strict", "history")
        assert all(g in GROUPS for g in extra), f"unknown feature group in {extra}"
        self.gbdt_params = gbdt_params or dict(num_leaves=31, min_data_in_leaf=200, learning_rate=0.05,
                                               feature_fraction=0.8)
        self.device, self.max_rounds, self.lib = device, max_rounds, lib
        self.features = FEATURES + (NEG_FEATURES if use_neg else []) + [f for g in extra for f in GROUPS[g]]
        self.new = NewItemScorer(new_window_days, meta) if new_items else None
        self.classes = [SKIP, PLAY]          # typed head: response codes in class order (binary: skip / play)

    def __getstate__(self):                  # the dense co-click table is a cache: rebuilt on first use
        d = dict(self.__dict__)
        if isinstance(d.get("st"), dict) and "_cooc_dense" in d["st"]:
            d["st"] = {k: v for k, v in d["st"].items() if k != "_cooc_dense"}
        return d

    def __setstate__(self, d):               # v1 pickles: fill the new fields
        self.__dict__.update(d)
        self.cfg.setdefault("extra", ())
        self.cfg.setdefault("heads", "binary")
        self.cfg.setdefault("vectors", "svd")
        self.cfg.setdefault("ft", {})
        self.cfg.setdefault("k_new", 0)
        self.__dict__.setdefault("new", None)
        self.__dict__.setdefault("classes", [SKIP, PLAY])
        self.__dict__.setdefault("lib", "lgb")
        self.__dict__.setdefault("task", "binary")

    # ---------------------------------------------------------------- state (vectors + stats) from a window
    def _state(self, cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_end, slates=None):
        """All model state from clicks / impressions with ts < t_end (slates: training Slates, cut here too)."""
        c = ct < t_end
        m = imp_ts < t_end
        st = {}
        if self.cfg.get("vectors", "svd") == "svd":
            st["V"] = item_vectors(cu[c], ci[c], n_users, n_items, self.cfg["dim"], self.cfg["row_pow"],
                                   self.cfg["col_pow"], self.cfg["seed"])
        else:
            sl = slates.subset(slates.ts < t_end) if slates is not None else Slates(
                np.zeros((0, 1), np.int64), np.zeros(0, np.int64), np.zeros((0, HL), np.int64),
                np.zeros(0, np.int64), np.zeros(0, np.int64))
            kw = dict(self.cfg.get("ft") or {})
            kw.setdefault("seed", self.cfg["seed"])
            st["V"], info = two_pass_vectors(cu[c], ci[c], n_users, n_items, sl, self.cfg["vectors"], **kw)
            self.vec_info = getattr(self, "vec_info", []) + [dict(info, t_end=int(t_end))]
        st["cooc_keys"], st["cooc_val"], st["nb"] = coclick(cu[c], ci[c], n_users, n_items)
        st["clk"] = np.bincount(ci[c], minlength=n_items).astype(F32)
        st["imp"] = np.bincount(imp_item[m], minlength=n_items).astype(F32)
        st["iclk"] = np.bincount(imp_item[m], weights=imp_clk[m], minlength=n_items).astype(F32)
        st["pop_order"] = np.argsort(-st["clk"], kind="stable")
        st["n_items"] = n_items
        # item replay share: clicks on an item by a user who had clicked it before
        uu, ii, tt = cu[c], ci[c], ct[c]
        o = np.lexsort((tt, ii, uu))
        rep = np.r_[False, (uu[o][1:] == uu[o][:-1]) & (ii[o][1:] == ii[o][:-1])]
        st["rep"] = np.bincount(ii[o], weights=rep, minlength=n_items).astype(F32)
        st["rep_g"] = float((rep.sum() + 1) / (len(rep) + 10))
        return st

    # ---------------------------------------------------------------- features
    def _item_stat_feats(self, st, items, clk=None, imp=None, iclk=None, tot_clk=None, tot_imp=None, tot_iclk=None):
        """Item-level stats; per-pair as-of arrays override the state's (end-of-window) counts."""
        ni = st["n_items"]
        if clk is None:
            clk, imp, iclk = st["clk"][items], st["imp"][items], st["iclk"][items]
            tot_clk, tot_imp, tot_iclk = st["clk"].sum(), st["imp"].sum(), st["iclk"].sum()
        g = (tot_iclk + 1.0) / (tot_imp + 10.0)
        pn = self.cfg["prior_n"]
        return {"item_clk_share": np.log((clk + 1.0) / (tot_clk + ni)).astype(F32),
                "item_imp_share": np.log((imp + 1.0) / (tot_imp + ni)).astype(F32),
                "item_ctr": ((iclk + pn * g) / (imp + pn)).astype(F32)}

    def _features(self, st, hb, cand, item_stats=None):
        """hb HistBatch, cand (n, k) -> dict of (n*k,) feature arrays. item_stats overrides (as-of)."""
        H = hb.H
        n, k = cand.shape
        V = st["V"]
        ok = H >= 0
        hv = V[np.maximum(H, 0)] * ok[..., None]                     # (n, HL, d)
        q = hv.sum(1)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        q3 = hv[:, -3:].sum(1)
        q3 /= np.maximum(np.linalg.norm(q3, axis=1, keepdims=True), 1e-9)
        cs = np.maximum(cand, 0)
        cv = V[cs]                                                    # (n, k, d)
        f = {}
        f["aff_mean"] = np.einsum("nd,nkd->nk", q, cv)
        sims = np.einsum("nhd,nkd->nkh", hv, cv)
        sims = np.where(ok[:, None, :], sims, -2.0)
        f["aff_max"] = sims.max(2)
        f["aff_last"] = np.where(ok[:, -1:], sims[:, :, -1], -2.0)
        f["aff_recent3"] = np.einsum("nd,nkd->nk", q3, cv)
        f["aff_rank"] = self._aff_rank(st, q, f["aff_mean"])
        eq = (cand[:, :, None] == H[:, None, :]) & ok[:, None, :]
        f["in_hist"] = eq.sum(2).astype(F32)
        last_pos = np.where(eq.any(2), _last_true(eq), 99)
        f["clicks_ago"] = last_pos.astype(F32)
        hl = ok.sum(1).astype(F32)
        f["hist_len"] = np.repeat(hl[:, None], k, 1)
        hu = np.array([len(np.unique(r[r >= 0])) for r in H], F32)
        f["hist_uniq"] = np.repeat(hu[:, None], k, 1)
        ni = st["n_items"]
        pk = (np.maximum(H, 0)[:, None, :].astype(np.int64) * ni + cs[:, :, None])  # (n, k, HL)
        cv_ = _cooc_lookup(st, pk) * ok[:, None, :]
        f["cooc_sum"] = cv_.sum(2)
        f["cooc_norm"] = f["cooc_sum"] / np.sqrt(st["clk"][cs] + 1.0) / np.sqrt(hl[:, None] + 1.0)
        its = item_stats if item_stats is not None else self._item_stat_feats(st, cs.ravel())
        for nm, v in its.items():
            f[nm] = v.reshape(n, k)
        f["item_has_vec"] = (np.abs(cv).sum(2) > 0).astype(F32)
        if self.cfg["use_neg"]:
            N = hb.N[:, -4 * HL:]
            okn = N >= 0
            eqn = (cand[:, :, None] == N[:, None, :]) & okn[:, None, :]
            f["neg_cnt"] = eqn.sum(2).astype(F32)
            qn = (V[np.maximum(N, 0)] * okn[..., None]).sum(1)
            qn /= np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-9)
            f["aff_neg"] = np.einsum("nd,nkd->nk", qn, cv)
        if self.cfg["extra"]:
            self._extra_features(st, hb, cand, cs, cv, f)
        for nm in f:
            f[nm] = np.where(cand >= 0, f[nm], np.nan).astype(F32).ravel()
        return f

    def _extra_features(self, st, hb, cand, cs, cv, f):
        """Whole-history / time / skip / session / replay groups (only the groups in cfg['extra'])."""
        g = set(self.cfg["extra"])
        n, k = cand.shape
        V, ni = st["V"], st["n_items"]
        okc0, okn0 = hb.C >= 0, hb.N >= 0
        lc = max(int(okc0.sum(1).max()) if n else 0, 1)
        ln = max(int(okn0.sum(1).max()) if n else 0, 1)
        C, CT, okc = hb.C[:, -lc:], hb.CT[:, -lc:], okc0[:, -lc:]
        N, NT, okn = hb.N[:, -ln:], hb.NT[:, -ln:], okn0[:, -ln:]
        nclk = okc.sum(1).astype(F32)
        nneg = okn.sum(1).astype(F32)
        big = np.iinfo(np.int64).max
        t_new = np.maximum(np.where(okc, CT, -1).max(1, initial=-1), np.where(okn, NT, -1).max(1, initial=-1))
        t_old = np.minimum(np.where(okc, CT, big).min(1, initial=big), np.where(okn, NT, big).min(1, initial=big))
        rep = lambda x: np.repeat(np.asarray(x, F32)[:, None], k, 1)     # noqa: E731
        eqc = (cand[:, :, None] == C[:, None, :]) & okc[:, None, :]
        nanv = np.float32(np.nan)
        if "whole" in g:
            qa = _unit((V[np.maximum(C, 0)] * okc[..., None]).sum(1))
            f["aff_all"] = np.einsum("nd,nkd->nk", qa, cv)
            f["n_clk_all"] = rep(np.log1p(nclk))
            f["in_hist_all"] = eqc.sum(2).astype(F32)
            pk = np.maximum(C, 0)[:, None, :].astype(np.int64) * ni + cs[:, :, None]
            co = (_cooc_lookup(st, pk) * okc[:, None, :]).sum(2)
            f["cooc_all"] = co / np.sqrt(st["clk"][cs] + 1.0) / np.sqrt(nclk[:, None] + 1.0)
        # distinct event times (clicks and negatives), ascending, -1 padded first
        Tall = np.sort(np.concatenate([np.where(okc, CT, -1), np.where(okn, NT, -1)], 1), axis=1)
        dist = (Tall >= 0) & np.r_['1', np.ones((n, 1), bool), Tall[:, 1:] != Tall[:, :-1]]
        n_ev = dist.sum(1).astype(F32)
        if "time" in g:
            last = np.where(eqc, CT[:, None, :], -1).max(2)
            f["item_age"] = np.where(last >= 0, np.log1p(np.maximum(t_new[:, None] - last, 0) / 3600.0), nanv)
            span_h = np.where(t_new >= 0, (t_new - np.minimum(t_old, t_new)) / 3600.0, 0)
            f["user_span"] = rep(np.log1p(span_h))
            f["user_rate"] = rep(np.log1p(n_ev / (span_h / 24.0 + 1.0)))
        if "skip" in g:
            t_first_neg = np.where(okn, NT, big).min(1)
            clk_since = (okc & (CT >= t_first_neg[:, None])).sum(1)
            f["user_skip_rate"] = rep(np.where(nneg > 0, nneg / np.maximum(nneg + clk_since, 1), np.nan))
            # slates = distinct negative timestamps; no-click slate = no click at the same timestamp
            rowk = np.arange(n, dtype=np.int64)[:, None]
            span = int(max(CT.max(initial=0), NT.max(initial=0)) + 2)
            nk = np.unique((rowk * span + NT)[okn])
            ck = np.unique((rowk * span + CT)[okc])
            noclk = ~np.isin(nk, ck)
            ns = np.bincount(nk // span, minlength=n).astype(F32)
            nn = np.bincount(nk // span, weights=noclk, minlength=n).astype(F32)
            f["user_noclick_rate"] = rep(np.where(ns > 0, nn / np.maximum(ns, 1), np.nan))
            f["cand_neg_cnt"] = ((cand[:, :, None] == N[:, None, :]) & okn[:, None, :]).sum(2).astype(F32)
            qn = _unit((V[np.maximum(N, 0)] * okn[..., None]).sum(1))
            f["aff_neg_all"] = np.einsum("nd,nkd->nk", qn, cv)
        if "session" in g:
            # trailing run of distinct event times with gaps < SESSION_GAP, ending at the newest event
            T = np.where(dist, Tall, -1)
            Ts = -np.sort(-T, axis=1)                               # descending, -1 last
            valid = Ts >= 0
            gap = np.r_['1', np.zeros((n, 1)), Ts[:, :-1] - Ts[:, 1:]]
            brk = (gap >= SESSION_GAP) | ~valid
            brk[:, 0] = ~valid[:, 0]
            run = np.argmax(brk, axis=1)
            run = np.where(brk.any(1), run, Ts.shape[1])
            f["sess_len"] = rep(run)
            s_start = np.where(run > 0, Ts[np.arange(n), np.maximum(run - 1, 0)], big)
            f["cand_in_sess"] = (eqc & (CT[:, None, :] >= s_start[:, None, None])).any(2).astype(F32)
        if "replay" in g:
            Cs = np.sort(np.where(okc, C, -1), axis=1)
            uniq = ((Cs >= 0) & np.r_['1', np.ones((n, 1), bool), Cs[:, 1:] != Cs[:, :-1]]).sum(1)
            f["user_replay_share"] = rep(np.where(nclk > 0, (nclk - uniq) / np.maximum(nclk, 1), np.nan))
            f["item_replay_share"] = (st["rep"][cs] + 5 * st["rep_g"]) / (st["clk"][cs] + 5)

    def _aff_rank(self, st, q, aff):
        """Fraction of a fixed item sample (top-500 by clicks) with higher affinity than the candidate."""
        ref = st.get("_rank_ref")
        if ref is None:
            ref = st["V"][st["pop_order"][:500]]
            st["_rank_ref"] = ref
        s = np.sort(q @ ref.T, axis=1)                                 # (n, R)
        r = np.empty_like(aff)
        for j in range(len(q)):
            r[j] = 1.0 - np.searchsorted(s[j], aff[j]) / s.shape[1]
        return r

    def _matrix(self, f):
        return np.column_stack([f[nm] for nm in self.features]).astype(F32)

    def _X(self, st, hb, cand, item_stats=None, chunk=1024):
        """Feature matrix (n*k, F), computed in user chunks (the whole-history tensors are n x k x LONG)."""
        n, k = cand.shape
        out = []
        for s in range(0, n, chunk):
            sl = slice(s, min(n, s + chunk))
            its = None if item_stats is None else {a: b[s * k:sl.stop * k] for a, b in item_stats.items()}
            out.append(self._matrix(self._features(st, hb.take(sl), cand[sl], its)))
        return np.concatenate(out) if out else np.zeros((0, len(self.features)), F32)

    # ---------------------------------------------------------------- fit
    def _windows(self, t_min, t_end):
        """(t_lo, t_va, regime). GBDT rows = labelled events in [t_lo, t_end), early-stop rows = [t_va, t_end), state
        (vectors, co-click) from clicks before t_lo. The labelled span decides the regime:
          standard  : span >= train_days + 1 day -> the configured train_days / val_days, state before t_lo;
          short     : span < that (any length)   -> USER-FOLD state: the GBDT rows are the labelled events after the
                      first 10% of the span (early-stop rows = the last 25% of the span); rows of users in fold f
                      (user id % 2) get item vectors / co-click fitted on the OTHER fold's clicks before t_end, so a
                      row's own label never enters its state. Item counts and histories stay as-of. Cost: training
                      vectors come from half the users (and may use the other fold's later clicks), inference
                      vectors from all of them. (A pure time split leaves too few clicks for the state: 1-day test,
                      AUC 0.49, 7 trees.)"""
        span = t_end - t_min
        td, vd = self.cfg["train_days"], self.cfg["val_days"]
        if span >= (td + 1) * DAY:
            return t_end - int(td * DAY), t_end - int(vd * DAY), "standard"
        return (t_min + int(0.10 * span), t_end - int(0.25 * span),
                f"short (span {span / DAY:.2f} d < {td + 1:g} d): user-fold state, GBDT rows after the first 10%, "
                f"early-stop = last 25%")

    def fit(self, rows: Rows, t_end=None):
        """Learn everything from Phase 1 slate rows (labels needed). Leak-free scheme in the module docstring.
        Short histories are handled by _windows (regime logged, stored in self.fit_info)."""
        from toolkit import gbdt
        t = time.time()
        lab = rows.clicked >= 0
        cu, ci, ct = click_log(rows)
        cr = np.full(len(cu), PLAY, np.int64)
        nu_, ni_, nt_, nr_ = neg_log(rows)
        r_ts = rows.ev_ts[rows.event]
        t_end = int(r_ts.max()) + 1 if t_end is None else int(t_end)
        t_lo, t_va, regime = self._windows(int(r_ts[lab].min()) if lab.any() else t_end - DAY, t_end)
        imp_item, imp_ts, imp_clk = rows.item[lab], r_ts[lab], rows.clicked[lab].astype(F32)
        n_users, n_items = rows.n_users, rows.n_items
        sl = slates_from_rows(rows) if self.cfg.get("vectors", "svd") != "svd" else None
        # 1) state from data before the GBDT window (standard), or per user fold from the other fold (short)
        fold_mode = regime != "standard"
        if fold_mode:
            imp_user = rows.ev_user[rows.event[lab]]
            sts = [self._state(cu[cu % 2 != f], ci[cu % 2 != f], ct[cu % 2 != f], imp_item[imp_user % 2 != f],
                               imp_ts[imp_user % 2 != f], imp_clk[imp_user % 2 != f], n_users, n_items, t_end,
                               None if sl is None else sl.subset(sl.user % 2 != f))
                   for f in (0, 1)]
            st0 = sts[0]
        else:
            st0 = self._state(cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_lo, sl)
            sts = [st0, st0]
        # 2) GBDT rows: events in [t_lo, t_end) with labels; as-of item counts and as-of histories
        ev = np.flatnonzero((rows.ev_ts >= t_lo) & (rows.ev_ts < t_end))
        sub = rows.subset_events(ev)
        sub_lab = sub.clicked >= 0
        o = np.lexsort((np.arange(len(sub.event)), sub.event))
        o = o[sub_lab[o]]
        hb_all = HistBatch.from_logs((cu, ci, ct, cr), (nu_, ni_, nt_, nr_), sub.ev_user, sub.ev_ts)
        X_list, y_list, ts_list, it_list, ev_list = [], [], [], [], []
        sizes = np.bincount(sub.event[o], minlength=len(sub.ev_ts))
        groups = [(sz, f) for sz in np.unique(sizes[sizes > 0]) for f in ((0, 1) if fold_mode else (None,))]
        for sz, f in groups:                                        # by slate size (cand rectangular) [and fold]
            es = np.flatnonzero((sizes == sz) & ((sub.ev_user % 2 == f) if f is not None else True))
            if len(es) == 0:
                continue
            st_g = sts[f] if f is not None else st0
            oo = o[np.isin(sub.event[o], es)]
            cand = sub.item[oo].reshape(-1, sz)
            evs = sub.event[oo].reshape(-1, sz)[:, 0]
            tq = sub.ev_ts[sub.event[oo]]
            its = self._item_stat_feats(
                st_g, sub.item[oo],
                clk=asof_count(ci, ct, sub.item[oo], tq).astype(F32),
                imp=asof_count(imp_item, imp_ts, sub.item[oo], tq).astype(F32),
                iclk=asof_count(imp_item[imp_clk > 0], imp_ts[imp_clk > 0], sub.item[oo], tq).astype(F32),
                tot_clk=np.searchsorted(np.sort(ct), tq).astype(F32),
                tot_imp=np.searchsorted(np.sort(imp_ts), tq).astype(F32),
                tot_iclk=np.searchsorted(np.sort(imp_ts[imp_clk > 0]), tq).astype(F32))
            X_list.append(self._X(st_g, hb_all.take(evs), cand, its))
            y_list.append(self._labels(sub, oo, hb_all.C, np.repeat(evs, sz), cand.ravel()))
            ts_list.append(tq); it_list.append(cand.ravel()); ev_list.append(np.repeat(evs, sz))
        X = np.concatenate(X_list); y = np.concatenate(y_list); tq = np.concatenate(ts_list)
        for gname in self.cfg["shuffle_groups"]:                    # paired noise control for the feature gates
            rng = np.random.default_rng(1234)
            for nm in GROUPS[gname]:
                j = self.features.index(nm)
                X[:, j] = X[rng.permutation(len(X)), j]
        va = tq >= t_va
        typed = self.cfg["heads"] == "typed"
        if typed:
            self.classes = [int(c) for c in np.unique(y)]
            yk = np.searchsorted(self.classes, y)
        else:
            yk = _is_pos(y).astype(F32)
        if va.all() or not va.any():                                 # degenerate split: last third by time
            va = tq >= np.quantile(tq, 2 / 3)
            regime += "; early-stop = last third of the GBDT rows"
        self.fit_info = dict(regime=regime, train_rows=int((~va).sum()), es_rows=int(va.sum()), t_lo=int(t_lo),
                             t_va=int(t_va), t_end=int(t_end), state_clicks=int(sum(s["clk"].sum() for s in sts) / 2 if fold_mode else (ct < t_lo).sum()))
        _log(f"window regime: {regime}; state from {self.fit_info['state_clicks']:,} clicks (mean per fold in the short regime)")
        _log(f"GBDT rows {len(y):,} (train {int((~va).sum()):,} / early-stop {int(va.sum()):,}), "
             f"positive {_is_pos(y).mean():.3f}, classes {[TYPE_NAMES[c] for c in self.classes]}, "
             f"features {len(self.features)} ({time.time() - t:.0f}s)")
        task = "multiclass" if (typed and len(self.classes) > 2) else "binary"
        if typed and len(self.classes) == 2:
            yk = (yk == 1).astype(F32)                               # binary on the second class
        self.task = task
        self.gbdt_bag = [gbdt.fit(X[~va], yk[~va], X[va], yk[va], task=task, lib=self.lib, device=self.device,
                                  params=self.gbdt_params, rounds=self.max_rounds, early_stop=self.cfg["early_stop"],
                                  seed=self.cfg["seed"] + j, num_class=len(self.classes) if task == "multiclass" else None)
                         for j in range(max(1, int(self.cfg.get("n_seeds", 1))))]
        self.gbdt = self.gbdt_bag[0]
        # 3) new-item scorer weights: every GBDT row's item treated as new, recent window before t_lo
        if self.new is not None:
            self._fit_new(st0, cu, ci, ct, cr, rows, t_lo, np.concatenate(ev_list), sub, hb_all,
                          np.concatenate(it_list), _is_pos(y))
        # 4) refit state on the whole window for inference
        self.st = self._state(cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_end, sl)
        self.n_items, self.n_users, self.t_end = n_items, n_users, t_end
        if self.new is not None:
            c = ct < t_end
            self._user_csr(cu[c], ci[c], n_users)
            self.recent = (np.zeros(0, np.int64),) * 4
            self.new.state = None
        _log(f"fit done in {time.time() - t:.0f}s; {self.gbdt[0]} best_iter {self.gbdt[2]}")
        return self

    def _labels(self, sub, oo, C, ev_rows, items, chunk=20000):
        """Response code per GBDT row: etype if given; else clicked -> play (or replay if replay_mode='history'
        and the item is already in the as-of click history C[ev_rows]), shown-not-clicked -> skip."""
        if sub.etype is not None:
            return sub.etype[oo].astype(np.int64)
        y = np.where(sub.clicked[oo] == 1, PLAY, SKIP).astype(np.int64)
        if self.cfg["replay_mode"] == "history":
            seen = np.concatenate([((C[ev_rows[s:s + chunk]] == items[s:s + chunk, None])).any(1)
                                   for s in range(0, len(items), chunk)])
            y = np.where((y == PLAY) & seen, REPLAY, y)
        return y

    def _user_csr(self, u, i, n_users):
        o = np.lexsort((i, u))
        self.u_ptr = np.r_[0, np.cumsum(np.bincount(u[o], minlength=n_users))]
        self.u_items = i[o]

    def _uhist(self, uu):
        if 0 <= uu < len(self.u_ptr) - 1:
            return self.u_items[self.u_ptr[uu]:self.u_ptr[uu + 1]]
        return np.zeros(0, np.int64)

    def _fit_new(self, st0, cu, ci, ct, cr, rows, t_lo, ev_rows, sub, hb_all, items, ypos, max_rows=200_000):
        W = self.new.window
        c = ct < t_lo
        self._user_csr(cu[c], ci[c], rows.n_users)
        V0 = st0["V"]
        taste = np.zeros((rows.n_users, V0.shape[1]), F32)
        np.add.at(taste, cu[c], V0[ci[c]])
        taste = _unit(taste)
        # the recent log the new-item scorer would see: clicks and impressions in [t_lo - W, t_lo)
        nu_, ni_, nt_, _ = neg_log(rows)
        m1, m2 = (ct >= t_lo - W) & c, (nt_ >= t_lo - W) & (nt_ < t_lo)
        log = (np.r_[cu[m1], nu_[m2]], np.r_[ci[m1], ni_[m2]], np.r_[ct[m1], nt_[m2]],
               np.r_[cr[m1], np.zeros(int(m2.sum()), np.int64)])
        # user histories for co-play: clicks before t_lo - W (older than the recent window)
        old = ct < t_lo - W
        o = np.lexsort((ci[old], cu[old]))
        ptr = np.r_[0, np.cumsum(np.bincount(cu[old][o], minlength=rows.n_users))]
        itm = ci[old][o]
        st = NewItemScorer.build(log, t_lo - 1, W, V0, lambda uu: itm[ptr[uu]:ptr[uu + 1]], taste, 0)
        rng = np.random.default_rng(self.cfg["seed"])
        sel = np.sort(rng.choice(len(items), min(max_rows, len(items)), replace=False))
        Cr = hb_all.C[:, -HL:]                                       # last HL clicks per event (memory)
        qe = _unit((V0[np.maximum(Cr, 0)] * (Cr >= 0)[..., None]).sum(1))
        F = np.concatenate([self.new.features(st, qe[ev_rows[s]], Cr[ev_rows[s]], items[s][:, None])
                            for s in np.array_split(sel, max(1, len(sel) // 20000))])
        self.new.fit_weights(F, ypos[sel])
        _log("new-item scorer weights " + " ".join(f"{a}={b:+.2f}" for a, b in
                                                    zip(NEW_FEATURES[:len(self.new.mu)] + ["bias"], self.new.w)))

    # ---------------------------------------------------------------- released responses -> new items
    def observe(self, users, items, ts, responses):
        """Add released responses (dense ids; items may be >= n_items) to the recent log and rebuild the new-item
        state (window = new_window_days before the newest timestamp)."""
        if self.new is None:
            raise RuntimeError("model was built with new_items=False")
        add = [np.asarray(x, np.int64).ravel() for x in (users, items, ts, responses)]
        self.recent = tuple(np.r_[a, b] for a, b in zip(self.recent, add))
        if len(self.recent[2]) == 0:                                 # nothing released yet: no new-item state
            return self
        t_now = int(self.recent[2].max())
        taste = np.zeros((self.n_users, self.st["V"].shape[1]), F32)
        cnt = np.diff(self.u_ptr)
        np.add.at(taste, np.repeat(np.arange(self.n_users), cnt), self.st["V"][self.u_items])
        self.new.state = NewItemScorer.build(self.recent, t_now, self.new.window, self.st["V"], self._uhist,
                                             _unit(taste), self.n_items)
        return self

    def is_new(self, cand):
        """True for item ids the GBDT cannot score: id >= n_items, or no training clicks and no impressions."""
        cand = np.asarray(cand, np.int64)
        known = (cand >= 0) & (cand < self.n_items)
        cs = np.clip(cand, 0, self.n_items - 1)
        cold = known & (self.st["clk"][cs] == 0) & (self.st["imp"][cs] == 0)
        return (cand >= self.n_items) | cold

    def _covered(self, cand):
        """True where the new-item state has seen the item in the released responses (shown or played)."""
        cand = np.asarray(cand, np.int64)
        st = None if self.new is None else self.new.state
        if st is None:
            return np.zeros(cand.shape, bool)
        ok = (cand >= 0) & (cand < st["n_all"])
        cs = np.clip(cand, 0, st["n_all"] - 1)
        return ok & ((st["imp"][cs] > 0) | (st["pop"][cs] > 0))

    def _new_hist(self, histories):
        """Last HL clicks with ids up to the new-item state's range (plays of new items kept: they feed co-play and
        re-offers), plus the taste vector from the known items among them."""
        n_all = self.new.state["n_all"]
        Cr = HistBatch.from_histories(histories, n_all, HL, 0).H
        kn = (Cr >= 0) & (Cr < self.n_items)
        q = _unit((self.st["V"][np.clip(Cr, 0, self.n_items - 1)] * kn[..., None]).sum(1))
        return Cr, q

    def _new_logit(self, histories, cand, nh=None):
        st = self.new.state
        Cr, q = nh if nh is not None else self._new_hist(histories)
        c2 = np.where(cand < st["n_all"], cand, 0)
        return self.new.logit(self.new.features(st, q, Cr, c2)).reshape(cand.shape)

    # ---------------------------------------------------------------- interface
    def _hb(self, histories):
        """HistBatch sized for the enabled features: long clicks only with extra groups, negatives only when a
        feature reads them (use_neg, time, skip, session)."""
        ex = set(self.cfg.get("extra", ()))
        cap = LONG if ex else HL
        cap_neg = LONG_NEG if (self.cfg.get("use_neg") or ex & {"time", "skip", "session"}) else 0
        return HistBatch.from_histories(histories, self.n_items, cap, cap_neg)

    def _known(self, histories):
        """Drop history items the model has never seen (ids outside 0..n_items-1)."""
        ni = self.n_items
        return [[e for e in h if 0 <= int(e[0]) < ni] for h in histories]

    def candidates(self, histories, k=50):
        st = self.st
        n = len(histories)
        hb = self._hb(histories)
        H = hb.H
        V = st["V"]
        ok = H >= 0
        q = (V[np.maximum(H, 0)] * ok[..., None]).sum(1)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        k_knn = min(k + HL + self.cfg["k_cooc"], self.n_items)
        out = np.full((n, k), -1, np.int64)
        new_top = self._new_candidates(histories, hb, k)
        k_old = k - (new_top.shape[1] if new_top is not None else 0)
        CH = 2048
        for s0 in range(0, n, CH):
            qq = q[s0:s0 + CH]
            sc = qq @ V.T                                         # (c, n_items)
            top = np.argpartition(-sc, k_knn - 1, axis=1)[:, :k_knn]
            top = np.take_along_axis(top, np.argsort(-np.take_along_axis(sc, top, 1), axis=1), 1)
            for j in range(len(qq)):
                r = s0 + j
                h = H[r][H[r] >= 0][::-1]
                seen, lst = set(), []

                def add(x, cap, lim):
                    c0 = 0
                    for it in x:
                        if len(lst) >= lim or c0 >= cap:
                            break
                        it = int(it)
                        if it >= 0 and it not in seen:
                            seen.add(it); lst.append(it); c0 += 1

                add(h, self.cfg["k_recent"], k_old)
                if len(h):
                    add(st["nb"][h[:5]].T.ravel(), self.cfg["k_cooc"], k_old)
                    add(top[j], k, k_old)
                add(st["pop_order"], k, k_old)
                if new_top is not None:
                    add(new_top[r], k, k)
                    add(st["pop_order"], k, k)
                out[r, :len(lst)] = lst
        return out

    def _new_candidates(self, histories, hb, k):
        kn = int(self.cfg.get("k_new", 0))
        if self.new is None or self.new.state is None or kn <= 0:
            return None
        st = self.new.state
        pool = np.flatnonzero(self.is_new(np.arange(st["n_all"])) & self._covered(np.arange(st["n_all"])))
        if len(pool) == 0:
            return None
        kn = min(kn, len(pool), k)
        nh = self._new_hist(histories)
        z = self._new_logit(histories, np.broadcast_to(pool, (len(hb), len(pool))).copy(), nh)
        # new items the user already played come first (re-offer), then the scorer's ranking
        Cr = nh[0]
        p = np.clip(np.searchsorted(pool, Cr), 0, len(pool) - 1)
        hit = (Cr >= 0) & (pool[p] == Cr)
        rr = np.broadcast_to(np.arange(len(Cr))[:, None], Cr.shape)
        z[rr[hit], p[hit]] += 1e3
        idx = np.argsort(-z, axis=1, kind="stable")[:, :kn]
        return pool[idx]

    def score_raw(self, histories, cand):
        """(n, k, n_classes) class probabilities (columns follow self.classes). Items the GBDT cannot score
        (is_new) AND that the released responses cover go to the new-item scorer (accept probability split play /
        skip); every other id < n_items goes to the GBDT (cold known items included); ids >= n_items that no
        released response covers are NaN (padding). The GBDT seed bag averages raw margins."""
        from toolkit import gbdt
        cand = np.asarray(cand, np.int64)
        n, k = cand.shape
        new = self.is_new(cand) & (cand >= 0) & self._covered(cand)
        known = (cand >= 0) & (cand < self.n_items) & ~new
        cs = np.where(known, cand, -1)
        hb = self._hb(histories)
        if hb.N.shape[1] and len(hb) >= 50 and not (hb.N >= 0).any() and not getattr(self, "_warned_neg", False):
            self._warned_neg = True
            _log("WARNING: the model reads negatives (skip / time / session features) but no history holds a "
                 "response 0 or 3 entry; those features are NaN. Pass exposures/skips, or refit with extra=('whole',).")
        X = self._X(self.st, hb, cs)
        K = len(self.classes)
        bag = getattr(self, "gbdt_bag", None) or [self.gbdt]
        z = np.mean([gbdt.predict(m, X, raw=True) for m in bag], axis=0)
        if self.task == "multiclass":
            z = z.reshape(n, k, K)
            e = np.exp(z - z.max(-1, keepdims=True))
            P = e / e.sum(-1, keepdims=True)
        else:
            p1 = 1.0 / (1.0 + np.exp(-z)).reshape(n, k)
            P = np.stack([1 - p1, p1], -1)
        P = np.where(known[..., None], P, np.nan)
        if new.any():
            obs = new
            if obs.any():
                pn = 1.0 / (1.0 + np.exp(-self._new_logit(histories, cand)))
                pos = [j for j, c in enumerate(self.classes) if c in (PLAY, REPLAY)]
                neg = [j for j, c in enumerate(self.classes) if c not in (PLAY, REPLAY)]
                Pn = np.zeros((n, k, K))
                Pn[..., pos[0]] = pn                                 # new items: accept counted as a first play
                Pn[..., neg[0]] = 1 - pn
                P = np.where(obs[..., None], Pn, P)
        return P

    def score_types(self, histories, cand):
        """{"play", "skip", "replay"[, "none"]} -> (n, k) probabilities; -inf on padding / unknown ids.
        Phase 1 mapping: P(skip) = P(shown, not clicked); P(replay) = 0 unless trained with replay labels."""
        P = self.score_raw(histories, cand)
        bad = ~np.isfinite(P).all(-1)
        out = {nm: np.zeros(P.shape[:2]) for nm in ("play", "skip", "replay")}
        for j, c in enumerate(self.classes):
            out[TYPE_NAMES[c]] = P[..., j]
        return {a: np.where(bad, -np.inf, b) for a, b in out.items()}

    def score(self, histories, cand):
        """p(accept) = P(play) + P(replay); -inf on padding / unknown ids."""
        P = self.score_types(histories, cand)
        return np.where(np.isfinite(P["play"]), P["play"] + P["replay"], -np.inf)

    @staticmethod
    def policy(scores, cand, rival_p=None, rival_w=1.0, objective=None, **knobs):
        return policy(scores, cand, rival_p, rival_w=rival_w, objective=objective, **knobs)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


def _last_true(eq):
    """Index (from the end, 0 = newest) of the newest True along the last axis; caller masks rows with none."""
    return np.argmax(eq[..., ::-1], axis=-1)


# ----------------------------------------------------------------------------------------------- policy

OBJECTIVES = ("accept_rate", "play_value", "choice_share")


def objective_values(scores, objective, rival_p=None, w_replay=1.5, w_skip=1.0, rival_odds=None, **_):
    """(n, k) value of offering cand[u, j] under an objective. scores: dict of type probabilities, or an (n, k)
    p(accept) array (then P(play) = p, P(skip) = 1 - p, P(replay) = 0).
      accept_rate : P(play) + P(replay)                    (H6 off: any positive response to OUR offer counts)
      play_value  : P(play) + w_replay P(replay) - w_skip P(skip)
      choice_share: expected share of the listener's choice in a market (H1, H7): odds o = a / (1 - a) against the
                    no-choice option; rivals add R = sum_j rival_p o_j (or `rival_odds`); offering the same item as
                    a rival splits it: share ~ (1 - q/2) o / (1 + o + R - q o), q = rival_p of that item."""
    if isinstance(scores, dict):
        play = np.asarray(scores["play"], float)
        skip = np.asarray(scores.get("skip", np.zeros_like(play)), float)
        repl = np.asarray(scores.get("replay", np.zeros_like(play)), float)
    else:
        play = np.asarray(scores, float); skip = 1 - play; repl = np.zeros_like(play)
    bad = ~np.isfinite(play)
    play, skip, repl = (np.where(bad, 0, x) for x in (play, skip, repl))
    acc = play + repl
    if objective == "accept_rate":
        v = acc
    elif objective == "play_value":
        v = play + w_replay * repl - w_skip * skip
    elif objective == "choice_share":
        a = np.clip(acc, 1e-6, 1 - 1e-6)
        o = a / (1 - a)
        q = np.zeros_like(o) if rival_p is None else np.clip(np.nan_to_num(np.asarray(rival_p, float)), 0, 1)
        R = (q * o).sum(1, keepdims=True) if rival_odds is None else np.broadcast_to(
            np.asarray(rival_odds, float).reshape(-1, 1), o[:, :1].shape)
        v = (1 - q / 2) * o / (1 + o + np.maximum(R - q * o, 0))
    else:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    return np.where(bad, -np.inf, v)


def policy(scores, cand, rival_p=None, rival_w=1.0, objective=None, reserve_new=0.0, is_new=None, **knobs):
    """One offer per user. objective None = v1 (argmax p * (1 - rival_w * rival_p)); else objective_values().
    reserve_new: share of users (those whose best new item comes closest to their best item) who are offered
    their best new item instead; is_new (n, k) bool, default the model's is_new(cand)."""
    cand = np.asarray(cand)
    if objective is None:
        s = scores
        if isinstance(s, dict):
            s = np.where(np.isfinite(s["play"]), s["play"] + s.get("replay", 0), -np.inf)
        s = np.asarray(s, float)
        if rival_p is not None:
            s = np.where(np.isfinite(s), s * (1.0 - rival_w * np.asarray(rival_p, float)), s)
    else:
        s = objective_values(scores, objective, rival_p=rival_p, **knobs)
    j = np.argmax(s, axis=1)
    out = cand[np.arange(len(j)), j]
    if reserve_new > 0:
        if is_new is None:
            is_new = _MODEL.is_new(cand) if _MODEL is not None else np.zeros(cand.shape, bool)
        sn = np.where(np.asarray(is_new) & np.isfinite(s), s, -np.inf)
        has = np.isfinite(sn).any(1)
        jn = np.argmax(sn, axis=1)
        best = s[np.arange(len(j)), j]
        rel = np.where(has, sn[np.arange(len(j)), jn] - best, -np.inf)    # <= 0; closest to 0 first
        n_res = min(int(round(reserve_new * len(j))), int(has.sum()))
        if n_res > 0:
            pick = np.argsort(-rel, kind="stable")[:n_res]
            out = out.copy()
            out[pick] = cand[pick, jn[pick]]
    dead = ~np.isfinite(s).any(axis=1)                            # all padding: no valid candidate in the row
    if dead.any():                                                # fall back to the most popular item: the model's,
        if _MODEL is not None:                                    # else the most frequent valid candidate here
            fb = int(_MODEL.st["pop_order"][0])
        else:
            ok = cand[np.isfinite(s) & (cand >= 0)]
            fb = int(np.bincount(ok).argmax()) if len(ok) else -1
        out = np.where(dead, fb, out)
    return out


# ----------------------------------------------------------------------------------------------- module API

_MODEL: OfferModel | None = None


def set_model(m: OfferModel):
    global _MODEL
    _MODEL = m


def candidates(histories, k=50):
    return _MODEL.candidates(histories, k)


def score(histories, cand):
    return _MODEL.score(histories, cand)


def score_types(histories, cand):
    return _MODEL.score_types(histories, cand)
