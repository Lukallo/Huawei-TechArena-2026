#!/usr/bin/env python3
"""Executor A (PREREG.md in ..): OfferModel subclass with extra ITEM features, compared paired vs shipped OfferModel on
pooled one-click test slates (harness copied from phase2/probes/2026-11-14_round2_gbdt/pooled.py).
  A1 item_dctr : time-decayed smoothed item CTR, w = exp(-(t_ref - t)/48h), prior 20 toward the decayed global rate
  A2 item_addx : sum over the item's impressions of (click - p_k) / (n_imp + 20); k = viewer's event index in the fit
                 data (bin 30+), p_k = (clk_k + 50 g) / (imp_k + 50), g = global click rate of the fit window
  A3 both
GBDT training rows: as-of (impressions strictly before the row's time, t_ref = row time), like lane A's item counts.
Serving: whole fit window, t_ref = t_end. p_k is pooled over the whole fit window (all < cut; ~1e3+ impressions per bin).
  python laneA_item.py <round-2 input dir> <seed> <A|B> [variants comma list, default ship,A1,A2,A3] [--control]
Writes per-slate arrays to res_<split>_s<seed>_<variant>.npz in this folder (for the paired bootstrap, report.py)."""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa
from toolkit import gbdt as G  # noqa

F32 = np.float32
TAU = 48 * 3600.0
GROUPS_A = {"A1": ["item_dctr"], "A2": ["item_addx"], "A3": ["item_dctr", "item_addx"]}


def event_index(rows):
    """Per event: how many earlier events (by time, ties by event id) the same user has in `rows`."""
    o = np.lexsort((np.arange(len(rows.ev_ts)), rows.ev_ts, rows.ev_user))
    u = rows.ev_user[o]
    start = np.r_[True, u[1:] != u[:-1]]
    first = np.maximum.accumulate(np.where(start, np.arange(len(o)), 0))
    k = np.empty(len(o), np.int64); k[o] = np.arange(len(o)) - first
    return k


class ItemPlus(offer.OfferModel):
    def __init__(self, new_feats=(), **kw):
        super().__init__(**kw)
        self.new_feats = list(new_feats)
        self.features = self.features + self.new_feats
        self._tq = None

    # per-impression arrays of the fit window, time-sorted per item, with cumulative sums for the as-of lookups
    def _prep(self, rows, t_end):
        lab = rows.clicked >= 0
        it = rows.item[lab].astype(np.int64); ts = rows.ev_ts[rows.event[lab]].astype(np.int64)
        y = rows.clicked[lab].astype(np.float64)
        m = ts < t_end; it, ts, y = it[m], ts[m], y[m]
        k = np.minimum(event_index(rows)[rows.event[lab]][m], 30)
        g = y.mean()
        ck = np.bincount(k, weights=y, minlength=31); ik = np.bincount(k, minlength=31)
        pk = (ck + 50 * g) / (ik + 50)
        res = y - pk[k]
        t0 = float(ts.min())
        e = np.exp((ts - t0) / TAU)                     # span ~7 d -> e <= ~e^3.5, no overflow
        o = np.lexsort((ts, it))
        self._P = dict(it=it[o], ts=ts[o], c_y=np.cumsum(y[o] * e[o]), c_e=np.cumsum(e[o]), c_r=np.cumsum(res[o]),
                       c_n=np.arange(1, len(o) + 1, dtype=np.float64), t0=t0,
                       g_ts=np.sort(ts), g_ye=np.cumsum((y * e)[np.argsort(ts, kind="stable")]),
                       g_e=np.cumsum(e[np.argsort(ts, kind="stable")]), n_items=rows.n_items, pk=pk, g=g)
        self.fit_info_A = dict(pk=np.round(pk, 4).tolist(), g=float(g), n_imp=int(len(it)))

    def _asof(self, items, tq):
        """Strictly-before cumulative sums per (item, tq). Returns (sum y e, sum e, sum res, n), global (sum y e, sum e)."""
        P = self._P
        items = np.asarray(items, np.int64); tq = np.asarray(tq, np.int64)
        scale = int(max(P["ts"].max(), tq.max()) - min(P["ts"].min(), tq.min()) + 2); tmin = min(P["ts"].min(), tq.min())
        key = P["it"] * scale + (P["ts"] - tmin)
        lo = np.searchsorted(key, items * scale, side="left")
        hi = np.searchsorted(key, items * scale + (tq - tmin), side="left")
        def cs(c):
            c0 = np.r_[0.0, c]
            return c0[hi] - c0[lo]
        gi = np.searchsorted(P["g_ts"], tq, side="left")
        return cs(P["c_y"]), cs(P["c_e"]), cs(P["c_r"]), (hi - lo).astype(np.float64), \
            np.r_[0.0, P["g_ye"]][gi], np.r_[0.0, P["g_e"]][gi]

    def _new_vals(self, items, tq):
        sye, se, sr, n, gye, ge = self._asof(items, tq)
        dec = np.exp(-(tq - self._P["t0"]) / TAU)          # converts sums of e^{(t-t0)/tau} to weights at t_ref = tq
        gd = (gye * dec + 1e-3) / (ge * dec + 1e-2)         # decayed global rate (tiny guard for empty pasts)
        out = {}
        if "item_dctr" in self.new_feats:
            out["item_dctr"] = ((sye * dec + 20 * gd) / (se * dec + 20)).astype(F32)
        if "item_addx" in self.new_feats:
            out["item_addx"] = (sr / (n + 20)).astype(F32)
        return out

    def _item_stat_feats(self, st, items, clk=None, imp=None, iclk=None, tot_clk=None, tot_imp=None, tot_iclk=None):
        d = super()._item_stat_feats(st, items, clk, imp, iclk, tot_clk, tot_imp, tot_iclk)
        if not self.new_feats:
            return d
        if clk is not None:                                  # GBDT training rows: as-of the row's time
            ki, tq = self._tq
            assert len(ki) == len(items) and np.array_equal(ki, items)
            d.update(self._new_vals(items, tq))
        else:                                                # serving: whole window, t_ref = t_end
            d.update({nm: st[nm][items] for nm in self.new_feats})
        return d

    def fit(self, rows, t_end=None):
        if not self.new_feats:
            return super().fit(rows, t_end)
        t_end = int(rows.ev_ts.max()) + 1 if t_end is None else int(t_end)
        self._prep(rows, t_end)
        orig = offer.asof_count

        def rec(key_ev, t_ev, key_q, t_q):                  # capture the GBDT rows' (item, time) for the as-of features
            self._tq = (np.asarray(key_q, np.int64), np.asarray(t_q, np.int64))
            return orig(key_ev, t_ev, key_q, t_q)
        offer.asof_count = rec
        try:
            super().fit(rows, t_end)
        finally:
            offer.asof_count = orig
        allit = np.arange(rows.n_items)
        v = self._new_vals(allit, np.full(rows.n_items, t_end, np.int64))
        for nm in self.new_feats:
            self.st[nm] = v[nm]
        self._P = None; self._tq = None
        return self


def make(variant, seed):
    kw = dict(lib="lgb", device="cpu", seed=seed)
    return offer.OfferModel(**kw) if variant == "ship" else ItemPlus(new_feats=GROUPS_A[variant], **kw)


def cut_of(rows, split):
    if split == "A":
        evs = np.argsort(rows.ev_ts, kind="stable")
        return int(rows.ev_ts[evs[int(0.8 * len(evs))]]), None
    return 1736553600, 1736640000


def metrics(score, S, C, rng):
    ok = S >= 0; auc = np.empty(len(S)); acc = np.empty(len(S))
    for r in range(len(S)):
        k = np.flatnonzero(ok[r]); pos = score[r, C[r]]; neg = score[r, k[k != C[r]]]
        auc[r] = ((pos > neg) + 0.5 * (pos == neg)).mean()
        acc[r] = float(k[np.argmax(score[r, k] + 1e-9 * rng.random(len(k)))] == C[r])
    return auc, acc


def main():
    rows, *_ = R.load(sys.argv[1])
    seed = int(sys.argv[2]); split = sys.argv[3]
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else ["ship", "A1", "A2", "A3"]
    control = "--control" in sys.argv
    cut, t_hi = cut_of(rows, split)
    print(f"seed {seed}, split {split}, cut {cut}, test end {t_hi}", flush=True)
    trm = rows.ev_ts < cut
    tem = (rows.ev_ts >= cut) & ((rows.ev_ts < t_hi) if t_hi else True)
    tr = rows.subset_events(np.flatnonzero(trm)); te = rows.subset_events(np.flatnonzero(tem))
    clicks, negs = offer.logs_from_rows(tr, None)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te); keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
    S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]; hk = [hs[i] for i in keep]; ok = S >= 0
    print(f"test slates {len(S):,}, users {len(np.unique(users)):,}", flush=True)
    rng = np.random.default_rng(seed)
    if "base" in variants:                               # CTR and mode 2 baselines (exactly as pooled.py)
        imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
        clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
        g = clk.sum() / imp.sum(); ctr_i = (clk + 20 * g) / (imp + 20)
        Si = np.where(ok, S, 0); ctr = np.where(ok, ctr_i[Si], -np.inf)
        c1 = tr.clicked == 1; pc = {}
        for u, i in zip(tr.ev_user[tr.event[c1]], tr.item[c1]):
            pc[(int(u), int(i))] = pc.get((int(u), int(i)), 0) + 1
        cnt = np.array([[pc.get((int(u), int(i)), 0) if i >= 0 else 0 for i in s] for u, s in zip(users, S)], float)
        mode2 = np.where(ok, cnt + 1e-3 * ctr_i[Si], -np.inf)
        for nm, sc in (("ctr", ctr), ("mode2", mode2)):
            auc, acc = metrics(sc, S, C, rng)
            np.savez(os.path.join(HERE, f"res_{split}_s{seed}_{nm}.npz"), auc=auc, acc=acc, users=users)
            print(f"{nm:<6} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f}", flush=True)
    for v in [x for x in variants if x != "base"]:
        t = time.time()
        m = make(v, seed).fit(tr, t_end=cut)
        sc = np.where(ok, np.nan_to_num(m.score(hk, S), nan=0, neginf=-1), -np.inf)
        auc, acc = metrics(sc, S, C, rng)
        np.savez(os.path.join(HERE, f"res_{split}_s{seed}_{v}.npz"), auc=auc, acc=acc, users=users)
        imp_ = G.importance(m.gbdt, m.features, top=len(m.features))
        rank = {n: (j + 1, gn) for j, (n, gn) in enumerate(imp_)}
        print(f"{v:<6} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f} best_iter {m.gbdt[2]} "
              f"({time.time() - t:.0f}s); {len(m.features)} features: {','.join(m.features)}", flush=True)
        print(f"       gain top8: " + ", ".join(f"{n} {gn:.0f}" for n, gn in imp_[:8])
              + " | new: " + ", ".join(f"{n} rank {rank[n][0]} gain {rank[n][1]:.0f}" for n in getattr(m, "new_feats", [])), flush=True)
        if v != "ship":
            stv = {nm: (float(np.nanmean(m.st[nm])), float(np.nanstd(m.st[nm]))) for nm in m.new_feats}
            print(f"       serving feature mean/std: {stv}; p_k/g: {m.fit_info_A['g']:.4f} "
                  f"{m.fit_info_A['pk'][:5]}..{m.fit_info_A['pk'][-2:]}", flush=True)
    if control:                                         # permuted training item ids, A3, seed 0 bijection
        perm = np.random.default_rng(0).permutation(rows.n_items); in_tr = rows.ev_ts[rows.event] < cut
        r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], np.where(in_tr, perm[rows.item], rows.item),
                              rows.ev_ts[rows.event], rows.clicked.astype(np.int64), rows.n_users, rows.n_items)
        t2m = (r2.ev_ts >= cut) & ((r2.ev_ts < t_hi) if t_hi else True)
        tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut)); te2 = r2.subset_events(np.flatnonzero(t2m))
        ctl = R.slate_auc(make("A3", seed).fit(tr2, t_end=cut), tr2, te2, query_hist=False)
        print(f"control A3 (permuted training item ids): within-slate AUC {ctl.mean():.4f} +- "
              f"{ctl.std(ddof=1) / np.sqrt(len(ctl)):.4f} ({len(ctl):,} slates)", flush=True)


if __name__ == "__main__":
    main()
