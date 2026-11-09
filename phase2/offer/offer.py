"""Lane A offer agent: candidate generator + p(click) scorer + single-offer policy (phase2/INTERFACE.md).

    import offer
    data = offer.load_phase1(["train.csv"])            # Phase 1 slate rows -> dense-int Rows (+ id maps)
    m = offer.OfferModel().fit(data.rows)              # item vectors + stats + LightGBM, all leak-free
    offer.set_model(m)                                 # module-level candidates/score/policy use it
    hs = offer.histories_from_rows(...)                # or build list[list[(item, ts, response)]] yourself
    cand = offer.candidates(hs, k=50)
    p = offer.score(hs, cand)
    choice = offer.policy(p, cand, rival_p=None)

Model (numpy/scipy + LightGBM via toolkit.gbdt):
  * item vectors: truncated SVD (rank `dim`) of the user x item click matrix, rows damped by n_u^-row_pow,
    columns by n_i^-col_pow (Phase 1 recipe), item vector = V * sqrt(s), then L2-normalised.
  * user taste = normalised mean of the vectors of the items the user clicked (from the history only, so new
    users work and nothing per-user is stored).
  * candidates: the user's recent / repeated clicks (re-click bonus), co-click neighbours of the last clicks,
    taste-kNN (dense dot product over all items; fine to ~1e5 items), then popular items as filler.
  * scorer: LightGBM binary on Phase 1 slate rows. Leak-free: GBDT rows come from the last `train_days` of the
    fit window; their item vectors are fitted on clicks BEFORE that window, and every count feature is an as-of
    count (strictly earlier timestamps). After training, vectors and counts are refitted on the whole window for
    inference (known drift: inference vectors / co-click counts are fitted on more clicks than the ones the GBDT rows saw).
  * policy: argmax of p * (1 - rival_w * rival_p) (rival_p None -> plain argmax).

History = list[(item_id, timestamp, response)], response 1 = click/choice, 0 = shown-not-chosen.
Only response==1 entries are used by default (Phase 1 histories hold clicks only).
"""
from __future__ import annotations

import os
import pickle
import sys
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path and not os.path.isdir(os.path.join(_HERE, "toolkit")):
    sys.path.insert(0, _ROOT)       # in the repo only; a venue bundle carries toolkit/ next to this file

F32 = np.float32
HL = 20          # Phase 1 histories hold the last 20 clicks
DAY = 86400


def _log(*a):
    print("[offer]", *a, file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------------------- data


@dataclass
class Rows:
    """Phase 1 slate data with dense int ids. Row level: one shown item. Event level: one slate + its history."""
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
                    self.hist_item[idx], self.hist_ts[idx], self.n_users, self.n_items)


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
    reveals clicks from before the data window). Deduplicated."""
    c = rows.clicked == 1
    u1, i1, t1 = rows.ev_user[rows.event[c]], rows.item[c], rows.ev_ts[rows.event[c]]
    lens = np.diff(rows.hist_ptr)
    u2 = np.repeat(rows.ev_user, lens)
    u = np.r_[u1, u2]; i = np.r_[i1, rows.hist_item]; t = np.r_[t1, rows.hist_ts]
    key = np.stack([u, i, t], 1)
    key = np.unique(key, axis=0)
    o = np.argsort(key[:, 2], kind="stable")
    return key[o, 0], key[o, 1], key[o, 2]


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


def item_vectors(u, i, n_users, n_items, dim=12, row_pow=0.5, col_pow=0.5, seed=0):
    """Truncated SVD of the binary user x item click matrix, rows damped by n_u^-row_pow and columns by
    n_i^-col_pow -> (n_items, dim) unit vectors (zero rows for items without clicks)."""
    X = sp.csr_matrix((np.ones(len(u), np.float64), (u, i)), shape=(n_users, n_items))
    X.data[:] = 1.0                      # binary (the constructor summed duplicates)
    rn = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1 / np.power(np.maximum(rn, 1), row_pow)) @ X
    cn = np.asarray(X.sum(0)).ravel()
    X = X @ sp.diags(1 / np.power(np.maximum(cn, 1e-9), col_pow))
    k = max(1, min(dim, min(X.shape) - 1))
    _, s, vt = svds(X, k=k, random_state=seed)
    V = vt.T * np.sqrt(s)
    nrm = np.linalg.norm(V, axis=1, keepdims=True)
    return np.where(nrm > 1e-9, V / np.maximum(nrm, 1e-12), 0).astype(F32)


def coclick(u, i, n_users, n_items, top=20):
    """Item-item co-click (same user) counts, binary per user. Returns (sorted pair keys a*n_items+b, counts) and
    each item's top neighbours by count / sqrt(n_a n_b) (n_items, top), -1 padded."""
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


def pad_histories(histories, cap=HL, use_neg=False):
    """Interface histories -> (n, cap) last clicked item ids (oldest..newest, -1 left-padded),
    plus (n, cap_neg) shown-not-chosen items when use_neg."""
    n = len(histories)
    H = np.full((n, cap), -1, np.int64)
    N = np.full((n, 4 * cap), -1, np.int64) if use_neg else None
    for r, h in enumerate(histories):
        if not h:
            continue
        hs = sorted(h, key=lambda x: x[1]) if any(h[j][1] > h[j + 1][1] for j in range(len(h) - 1)) else h
        c = [x[0] for x in hs if x[2] == 1][-cap:]
        if c:
            H[r, cap - len(c):] = c
        if use_neg:
            ng = [x[0] for x in hs if x[2] == 0][-4 * cap:]
            if ng:
                N[r, 4 * cap - len(ng):] = ng
    return H, N


# ----------------------------------------------------------------------------------------------- model

FEATURES = ["aff_mean", "aff_max", "aff_last", "aff_recent3", "aff_rank", "in_hist", "clicks_ago", "hist_len",
            "hist_uniq", "cooc_sum", "cooc_norm", "item_clk_share", "item_imp_share", "item_ctr", "item_has_vec"]
NEG_FEATURES = ["neg_cnt", "aff_neg"]


class OfferModel:
    def __init__(self, dim=12, row_pow=0.5, col_pow=0.5, train_days=3.0, val_days=1.0, use_neg=False,
                 gbdt_params=None, k_recent=10, k_cooc=10, prior_n=20.0, seed=0, device="cpu", max_rounds=3000):
        self.cfg = dict(dim=dim, row_pow=row_pow, col_pow=col_pow, train_days=train_days, val_days=val_days,
                        use_neg=use_neg, k_recent=k_recent, k_cooc=k_cooc, prior_n=prior_n, seed=seed)
        self.gbdt_params = gbdt_params or dict(num_leaves=31, min_data_in_leaf=200, learning_rate=0.05,
                                               feature_fraction=0.8)
        self.device, self.max_rounds = device, max_rounds
        self.features = FEATURES + (NEG_FEATURES if use_neg else [])

    # ---------------------------------------------------------------- state (vectors + stats) from a window
    def _state(self, cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_end):
        """All model state from clicks / impressions with ts < t_end."""
        c = ct < t_end
        m = imp_ts < t_end
        st = {}
        st["V"] = item_vectors(cu[c], ci[c], n_users, n_items, self.cfg["dim"], self.cfg["row_pow"],
                               self.cfg["col_pow"], self.cfg["seed"])
        st["cooc_keys"], st["cooc_val"], st["nb"] = coclick(cu[c], ci[c], n_users, n_items)
        st["clk"] = np.bincount(ci[c], minlength=n_items).astype(F32)
        st["imp"] = np.bincount(imp_item[m], minlength=n_items).astype(F32)
        st["iclk"] = np.bincount(imp_item[m], weights=imp_clk[m], minlength=n_items).astype(F32)
        st["pop_order"] = np.argsort(-st["clk"], kind="stable")
        st["n_items"] = n_items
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

    def _features(self, st, H, cand, N=None, item_stats=None):
        """H (n, HL) padded clicks, cand (n, k) -> dict of (n*k,) feature arrays. item_stats overrides (as-of)."""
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
        # rank of the item's taste affinity among all items (cheap proxy: share of popular-order sample above it)
        f["aff_rank"] = self._aff_rank(st, q, f["aff_mean"])
        eq = (cand[:, :, None] == H[:, None, :]) & ok[:, None, :]
        f["in_hist"] = eq.sum(2).astype(F32)
        last_pos = np.where(eq.any(2), _last_true(eq), 99)
        f["clicks_ago"] = last_pos.astype(F32)
        hl = ok.sum(1).astype(F32)
        f["hist_len"] = np.repeat(hl[:, None], k, 1)
        hu = np.array([len(np.unique(r[r >= 0])) for r in H], F32)
        f["hist_uniq"] = np.repeat(hu[:, None], k, 1)
        # co-click: sum over history of C[h, cand]
        ni = st["n_items"]
        pk = (np.maximum(H, 0)[:, None, :].astype(np.int64) * ni + cs[:, :, None])  # (n, k, HL)
        pos = np.searchsorted(st["cooc_keys"], pk.ravel())
        pos = np.minimum(pos, len(st["cooc_keys"]) - 1)
        hit = st["cooc_keys"][pos] == pk.ravel()
        cv_ = np.where(hit, st["cooc_val"][pos], 0).reshape(pk.shape) * ok[:, None, :]
        f["cooc_sum"] = cv_.sum(2)
        f["cooc_norm"] = f["cooc_sum"] / np.sqrt(st["clk"][cs] + 1.0) / np.sqrt(hl[:, None] + 1.0)
        its = item_stats if item_stats is not None else self._item_stat_feats(st, cs.ravel())
        for nm, v in its.items():
            f[nm] = v.reshape(n, k)
        f["item_has_vec"] = (np.abs(cv).sum(2) > 0).astype(F32)
        if self.cfg["use_neg"]:
            okn = N >= 0
            eqn = (cand[:, :, None] == N[:, None, :]) & okn[:, None, :]
            f["neg_cnt"] = eqn.sum(2).astype(F32)
            qn = (V[np.maximum(N, 0)] * okn[..., None]).sum(1)
            qn /= np.maximum(np.linalg.norm(qn, axis=1, keepdims=True), 1e-9)
            f["aff_neg"] = np.einsum("nd,nkd->nk", qn, cv)
        for nm in f:
            f[nm] = np.where(cand >= 0, f[nm], np.nan).astype(F32).ravel()
        return f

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

    # ---------------------------------------------------------------- fit
    def fit(self, rows: Rows, t_end=None):
        """Learn everything from Phase 1 slate rows (labels needed). Leak-free scheme in the module docstring."""
        from toolkit import gbdt
        t = time.time()
        lab = rows.clicked >= 0
        cu, ci, ct = click_log(rows)
        r_ts = rows.ev_ts[rows.event]
        t_end = int(r_ts.max()) + 1 if t_end is None else int(t_end)
        t_lo = t_end - int(self.cfg["train_days"] * DAY)
        t_va = t_end - int(self.cfg["val_days"] * DAY)
        imp_item, imp_ts, imp_clk = rows.item[lab], r_ts[lab], rows.clicked[lab].astype(F32)
        n_users, n_items = rows.n_users, rows.n_items
        # 1) state from data before the GBDT window
        st0 = self._state(cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_lo)
        # 2) GBDT rows: events in [t_lo, t_end) with labels; as-of item counts
        ev = np.flatnonzero((rows.ev_ts >= t_lo) & (rows.ev_ts < t_end))
        sub = rows.subset_events(ev)
        sub_lab = sub.clicked >= 0
        o = np.lexsort((np.arange(len(sub.event)), sub.event))
        o = o[sub_lab[o]]
        X_list, y_list, ts_list = [], [], []
        # group events by slate size so cand is rectangular
        sizes = np.bincount(sub.event[o], minlength=len(sub.ev_ts))
        H_all, N_all = self._train_histories(rows, ev, sub)
        for sz in np.unique(sizes[sizes > 0]):
            es = np.flatnonzero(sizes == sz)
            msk = np.isin(sub.event[o], es)
            oo = o[msk]
            cand = sub.item[oo].reshape(-1, sz)
            evs = sub.event[oo].reshape(-1, sz)[:, 0]
            tq = sub.ev_ts[sub.event[oo]]
            its = self._item_stat_feats(
                st0, sub.item[oo],
                clk=asof_count(ci, ct, sub.item[oo], tq).astype(F32),
                imp=asof_count(imp_item, imp_ts, sub.item[oo], tq).astype(F32),
                iclk=asof_count(imp_item[imp_clk > 0], imp_ts[imp_clk > 0], sub.item[oo], tq).astype(F32),
                tot_clk=np.searchsorted(np.sort(ct), tq).astype(F32),
                tot_imp=np.searchsorted(np.sort(imp_ts), tq).astype(F32),
                tot_iclk=np.searchsorted(np.sort(imp_ts[imp_clk > 0]), tq).astype(F32))
            f = self._features(st0, H_all[evs], cand, N_all[evs] if N_all is not None else None, its)
            X_list.append(self._matrix(f)); y_list.append(sub.clicked[oo]); ts_list.append(tq)
        X = np.concatenate(X_list); y = np.concatenate(y_list).astype(F32); tq = np.concatenate(ts_list)
        va = tq >= t_va
        _log(f"GBDT rows {len(y):,} (train {int((~va).sum()):,} / early-stop {int(va.sum()):,}), "
             f"ctr {y.mean():.3f}, features {len(self.features)} ({time.time() - t:.0f}s)")
        self.gbdt = gbdt.fit(X[~va], y[~va], X[va], y[va], task="binary", device=self.device,
                             params=self.gbdt_params, rounds=self.max_rounds, early_stop=100, seed=self.cfg["seed"])
        # 3) refit state on the whole window for inference
        self.st = self._state(cu, ci, ct, imp_item, imp_ts, imp_clk, n_users, n_items, t_end)
        self.n_items = n_items
        _log(f"fit done in {time.time() - t:.0f}s; best_iter {self.gbdt[2]}")
        return self

    def _train_histories(self, rows, ev, sub):
        """Padded as-of click histories (and negatives from the user's earlier slates in `rows`) for events `ev`."""
        hs = histories_from_rows(rows, ev, with_negatives=self.cfg["use_neg"])
        return pad_histories(hs, HL, self.cfg["use_neg"])

    # ---------------------------------------------------------------- interface
    def _known(self, histories):
        """Drop history items the model has never seen (ids outside 0..n_items-1): new items may appear between
        rounds, and indexing the item tables with them would crash."""
        ni = self.n_items
        return [[e for e in h if 0 <= int(e[0]) < ni] for h in histories]

    def candidates(self, histories, k=50):
        st = self.st
        histories = self._known(histories)
        n = len(histories)
        H, _ = pad_histories(histories, HL, False)
        V = st["V"]
        ok = H >= 0
        q = (V[np.maximum(H, 0)] * ok[..., None]).sum(1)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        k_knn = min(k + HL + self.cfg["k_cooc"], self.n_items)
        out = np.full((n, k), -1, np.int64)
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

                def add(x, cap):
                    c0 = 0
                    for it in x:
                        if len(lst) >= k or c0 >= cap:
                            break
                        it = int(it)
                        if it >= 0 and it not in seen:
                            seen.add(it); lst.append(it); c0 += 1

                add(h, self.cfg["k_recent"])
                if len(h):
                    add(st["nb"][h[:5]].T.ravel(), self.cfg["k_cooc"])
                    add(top[j], k)
                add(st["pop_order"], k)
                out[r, :len(lst)] = lst
        return out

    def score(self, histories, cand):
        from toolkit import gbdt
        cand = np.asarray(cand, np.int64)
        valid = (cand >= 0) & (cand < self.n_items)               # unknown item ids are scored as padding
        cand = np.where(valid, cand, -1)
        H, N = pad_histories(self._known(histories), HL, self.cfg["use_neg"])
        f = self._features(self.st, H, cand, N)
        z = gbdt.predict(self.gbdt, self._matrix(f), raw=True)
        p = 1.0 / (1.0 + np.exp(-z))
        return np.where(valid, p.reshape(cand.shape), -np.inf)

    @staticmethod
    def policy(scores, cand, rival_p=None, rival_w=1.0, **_):
        s = np.asarray(scores, float)
        if rival_p is not None:
            s = np.where(np.isfinite(s), s * (1.0 - rival_w * np.asarray(rival_p, float)), s)
        j = np.argmax(s, axis=1)
        out = np.asarray(cand)[np.arange(len(j)), j]
        dead = ~np.isfinite(s).any(axis=1)                        # all padding: no valid candidate in the row
        if dead.any() and _MODEL is not None:
            out = np.where(dead, int(_MODEL.st["pop_order"][0]), out)  # fall back to the most popular item
        return out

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


# ----------------------------------------------------------------------------------------------- module API

_MODEL: OfferModel | None = None


def set_model(m: OfferModel):
    global _MODEL
    _MODEL = m


def candidates(histories, k=50):
    return _MODEL.candidates(histories, k)


def score(histories, cand):
    return _MODEL.score(histories, cand)


def policy(scores, cand, rival_p=None, **knobs):
    return OfferModel.policy(scores, cand, rival_p, **knobs)
