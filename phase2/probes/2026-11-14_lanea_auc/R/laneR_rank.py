#!/usr/bin/env python3
"""Executor R (PREREG2.md in ..): lane A's own features (unchanged), GBDT trained with a LightGBM RANKING objective,
grouped by event. Only training slates with exactly one click (and >= 2 rows) become groups, label 1 = clicked item.
Early-stop split unchanged (lane A's time-last part of the GBDT rows) -> validation groups (same one-click filter);
early stopping on ndcg@1. R1 = lambdarank (decision), R2 = rank_xendcg (report only). Scoring: the raw ranking score
(OfferModel applies a sigmoid to it, monotone, so the within-slate order is the raw score's order).
Implementation: fit() is the parent's; the GBDT rows' event ids are captured from _labels (called once per row block
in the same order as X), and toolkit.gbdt.fit is wrapped for the one call to turn it into a grouped rank fit.
  python laneR_rank.py <round-2 input dir> <seed> <A|B> [variants, default base,ship,R1,R2] [--control]"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa
from toolkit import gbdt as G  # noqa

OBJS = {"R1": "lambdarank", "R2": "rank_xendcg"}


def _one_click_groups(ev, y):
    """Indices of rows whose event has exactly one positive and >= 2 rows, sorted (stably) by event."""
    u, inv = np.unique(ev, return_inverse=True)
    npos = np.bincount(inv, weights=y); nrow = np.bincount(inv)
    keep = np.flatnonzero(((npos == 1) & (nrow >= 2))[inv])
    return keep[np.argsort(ev[keep], kind="stable")]


class RankOffer(offer.OfferModel):
    def __init__(self, objective="lambdarank", **kw):
        super().__init__(**kw)
        self.objective = objective
        self.rank_info = {}

    def _labels(self, sub, oo, C, ev_rows, items, *a, **k):
        self._cap_ev.append(np.asarray(ev_rows, np.int64)); self._cap_sub = sub
        return super()._labels(sub, oo, C, ev_rows, items, *a, **k)

    def fit(self, rows, t_end=None):
        self._cap_ev = []; self._cap_sub = None
        orig_fit, orig_obj = G.fit, G.OBJ["rank"]
        me = self

        def rank_fit(Xtr, ytr, Xva=None, yva=None, task="binary", params=None, **kw):
            assert task == "binary" and Xva is not None
            ev = np.concatenate(me._cap_ev); tq = me._cap_sub.ev_ts[ev]
            assert len(ev) == len(Xtr) + len(Xva)
            va = tq >= me.fit_info["t_va"]
            if va.all() or not va.any():
                va = tq >= np.quantile(tq, 2 / 3)
            assert va.sum() == len(Xva)
            etr, eva = ev[~va], ev[va]
            itr = _one_click_groups(etr, ytr); iva = _one_click_groups(eva, yva)
            me.rank_info = dict(tr_rows=len(itr), tr_groups=len(np.unique(etr[itr])), va_rows=len(iva),
                                va_groups=len(np.unique(eva[iva])), tr_rows_all=len(Xtr), va_rows_all=len(Xva))
            print(f"[R] {me.objective}: rank groups train {me.rank_info['tr_groups']:,} ({len(itr):,} rows of "
                  f"{len(Xtr):,}), early-stop {me.rank_info['va_groups']:,} ({len(iva):,} rows of {len(Xva):,})",
                  flush=True)
            p = {**(params or {}), "ndcg_eval_at": [1]}
            return orig_fit(Xtr[itr], ytr[itr], Xva[iva], yva[iva], task="rank", params=p,
                            gtr=etr[itr], gva=eva[iva], **kw)
        G.fit = rank_fit; G.OBJ["rank"] = (self.objective,) + orig_obj[1:]
        try:
            super().fit(rows, t_end)
        finally:
            G.fit = orig_fit; G.OBJ["rank"] = orig_obj
            self._cap_ev = None; self._cap_sub = None
        self.task = "binary"                     # scoring path: sigmoid(raw rank score), order-preserving
        return self


def make(variant, seed):
    kw = dict(lib="lgb", device="cpu", seed=seed)
    return offer.OfferModel(**kw) if variant == "ship" else RankOffer(objective=OBJS[variant], **kw)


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
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else ["base", "ship", "R1", "R2"]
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
    for v in [x for x in variants if x not in ("base", "none")]:
        t = time.time()
        m = make(v, seed).fit(tr, t_end=cut)
        sc = np.where(ok, np.nan_to_num(m.score(hk, S), nan=0, neginf=-1), -np.inf)
        auc, acc = metrics(sc, S, C, rng)
        np.savez(os.path.join(HERE, f"res_{split}_s{seed}_{v}.npz"), auc=auc, acc=acc, users=users)
        imp_ = G.importance(m.gbdt, m.features, top=len(m.features))
        rank = {n: (j + 1, gn) for j, (n, gn) in enumerate(imp_)}
        print(f"{v:<6} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f} best_iter {m.gbdt[2]} "
              f"({time.time() - t:.0f}s); {len(m.features)} features: {','.join(m.features)}", flush=True)
        print(f"       gain top8: " + ", ".join(f"{n} {gn:.0f}" for n, gn in imp_[:8]), flush=True)
        if v != "ship":
            print(f"       TREES KEPT {m.gbdt[2]}{'  <-- BELOW 10' if m.gbdt[2] < 10 else ''}; rank_info {m.rank_info}", flush=True)
    if control:                                         # permuted training item ids, R1, seed 0 bijection
        perm = np.random.default_rng(0).permutation(rows.n_items); in_tr = rows.ev_ts[rows.event] < cut
        r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], np.where(in_tr, perm[rows.item], rows.item),
                              rows.ev_ts[rows.event], rows.clicked.astype(np.int64), rows.n_users, rows.n_items)
        t2m = (r2.ev_ts >= cut) & ((r2.ev_ts < t_hi) if t_hi else True)
        tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut)); te2 = r2.subset_events(np.flatnonzero(t2m))
        mc = make("R1", seed).fit(tr2, t_end=cut); ctl = R.slate_auc(mc, tr2, te2, query_hist=False)
        print(f"control R1 (permuted training item ids): within-slate AUC {ctl.mean():.4f} +- "
              f"{ctl.std(ddof=1) / np.sqrt(len(ctl)):.4f} ({len(ctl):,} slates); trees {mc.gbdt[2]}", flush=True)


if __name__ == "__main__":
    main()
