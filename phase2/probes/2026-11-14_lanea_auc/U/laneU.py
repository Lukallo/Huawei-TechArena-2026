#!/usr/bin/env python3
"""Executor U (PREREG2.md row U): OfferModel subclass adding two user x item features.
  uxi_dclk : sum over the user's past clicks of the candidate of 0.95^(user events strictly between that click and now)
  uxi_top  : 1 if the candidate is (tied for) the user's most-clicked item so far, else 0 (0 for users without clicks)
Both come from the row's as-of history (clicks + shown-not-clicked negatives): GBDT training rows use OfferModel's
hb_all (entries strictly before the row's event, fit data only); serving uses the training-period history. A user
"event" = a distinct timestamp among the user's history entries (every labelled fit event leaves at least one click
or negative at its timestamp). The serving HistBatch is widened to LONG clicks / LONG_NEG negatives (the default
features only read the last HL clicks, so they are unchanged); on round 2 no fit user exceeds either cap (max 34
events per user). Harness = A/laneA_item.py (splits, slates, metrics, CTR / mode 2, control), unchanged.
  python laneU.py <round-2 input dir> <seed> <A|B> [variants, default base,ship,U,Udclk] [--control]"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "A"))
import laneA_item as L  # noqa  (sets up the offer / catboost_run / toolkit paths)
offer, R, G = L.offer, L.R, L.G

F32 = np.float32
DECAY = 0.95
GROUPS_U = {"U": ["uxi_dclk", "uxi_top"], "Udclk": ["uxi_dclk"]}


def uxi_feats(hb, cand):
    """(n, k) uxi_dclk, uxi_top from HistBatch hb (all entries are as-of)."""
    n, k = cand.shape
    okc0, okn0 = hb.C >= 0, hb.N >= 0
    lc = max(int(okc0.sum(1).max()) if n else 0, 1)
    ln = max(int(okn0.sum(1).max()) if n else 0, 1)
    C, CT, okc = hb.C[:, -lc:], hb.CT[:, -lc:], okc0[:, -lc:]
    NT, okn = hb.NT[:, -ln:], okn0[:, -ln:]
    Tall = np.sort(np.concatenate([np.where(okc, CT, -1), np.where(okn, NT, -1)], 1), axis=1)
    dist = (Tall >= 0) & np.r_['1', np.ones((n, 1), bool), Tall[:, 1:] != Tall[:, :-1]]
    # events after each click = distinct event times > the click's time
    after = (dist[:, None, :] & (Tall[:, None, :] > CT[:, :, None])).sum(2)            # (n, lc)
    w = np.where(okc, DECAY ** after, 0.0)
    eqc = (cand[:, :, None] == C[:, None, :]) & okc[:, None, :]                       # (n, k, lc)
    dclk = (eqc * w[:, None, :]).sum(2)
    cnt = eqc.sum(2)
    ccnt = ((C[:, :, None] == C[:, None, :]) & okc[:, :, None] & okc[:, None, :]).sum(2)
    mx = ccnt.max(1)
    top = ((cnt > 0) & (cnt == mx[:, None])).astype(F32)
    return dclk.astype(F32), top


class UxI(offer.OfferModel):
    def __init__(self, new_feats=(), **kw):
        super().__init__(**kw)
        self.new_feats = list(new_feats)
        self.features = self.features + self.new_feats

    def _hb(self, histories):
        if not self.new_feats:
            return super()._hb(histories)
        return offer.HistBatch.from_histories(histories, self.n_items, offer.LONG, offer.LONG_NEG)

    def _features(self, st, hb, cand, item_stats=None):
        f = super()._features(st, hb, cand, item_stats)
        if self.new_feats:
            d, t = uxi_feats(hb, cand)
            for nm, v in (("uxi_dclk", d), ("uxi_top", t)):
                if nm in self.new_feats:
                    f[nm] = np.where(cand >= 0, v, np.nan).astype(F32).ravel()
        return f


def make(variant, seed):
    kw = dict(lib="lgb", device="cpu", seed=seed)
    return offer.OfferModel(**kw) if variant == "ship" else UxI(new_feats=GROUPS_U[variant], **kw)


def main():
    rows, *_ = R.load(sys.argv[1])
    seed = int(sys.argv[2]); split = sys.argv[3]
    variants = sys.argv[4].split(",") if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else ["base", "ship", "U", "Udclk"]
    control = "--control" in sys.argv
    cut, t_hi = L.cut_of(rows, split)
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
    if "base" in variants:                               # CTR and mode 2 baselines (exactly as laneA_item.py)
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
            auc, acc = L.metrics(sc, S, C, rng)
            np.savez(os.path.join(HERE, f"res_{split}_s{seed}_{nm}.npz"), auc=auc, acc=acc, users=users)
            print(f"{nm:<6} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f}", flush=True)
    for v in [x for x in variants if x != "base"]:
        t = time.time()
        m = make(v, seed).fit(tr, t_end=cut)
        sc = np.where(ok, np.nan_to_num(m.score(hk, S), nan=0, neginf=-1), -np.inf)
        auc, acc = L.metrics(sc, S, C, rng)
        np.savez(os.path.join(HERE, f"res_{split}_s{seed}_{v}.npz"), auc=auc, acc=acc, users=users)
        imp_ = G.importance(m.gbdt, m.features, top=len(m.features))
        rank = {n: (j + 1, gn) for j, (n, gn) in enumerate(imp_)}
        tot = sum(gn for _, gn in imp_)
        print(f"{v:<6} slateAUC {auc.mean():.4f} slate_acc {acc.mean():.4f} best_iter {m.gbdt[2]} "
              f"({time.time() - t:.0f}s); {len(m.features)} features: {','.join(m.features)}", flush=True)
        print(f"       gain top8: " + ", ".join(f"{n} {gn:.0f}" for n, gn in imp_[:8])
              + " | new: " + ", ".join(f"{n} rank {rank[n][0]} gain {rank[n][1]:.0f} ({rank[n][1] / tot:.1%})"
                                      for n in getattr(m, "new_feats", [])), flush=True)
        if v != "ship":                                   # coverage on the test slates (serving values)
            hb = m._hb(hk); d, tp = uxi_feats(hb, np.where(ok, S, -1))
            print(f"       test-slate cells: uxi_dclk>0 {d[ok].astype(bool).mean():.3f} (mean|>0 "
                  f"{d[ok][d[ok] > 0].mean():.3f}), uxi_top=1 {tp[ok].mean():.3f}; clicked item: dclk>0 "
                  f"{(d[np.arange(len(S)), C] > 0).mean():.3f}, top {tp[np.arange(len(S)), C].mean():.3f}", flush=True)
    if control:                                         # permuted training item ids, decision variant U, seed-0 bijection
        perm = np.random.default_rng(0).permutation(rows.n_items); in_tr = rows.ev_ts[rows.event] < cut
        r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], np.where(in_tr, perm[rows.item], rows.item),
                              rows.ev_ts[rows.event], rows.clicked.astype(np.int64), rows.n_users, rows.n_items)
        t2m = (r2.ev_ts >= cut) & ((r2.ev_ts < t_hi) if t_hi else True)
        tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut)); te2 = r2.subset_events(np.flatnonzero(t2m))
        ctl = R.slate_auc(make("U", seed).fit(tr2, t_end=cut), tr2, te2, query_hist=False)
        print(f"control U (permuted training item ids): within-slate AUC {ctl.mean():.4f} +- "
              f"{ctl.std(ddof=1) / np.sqrt(len(ctl)):.4f} ({len(ctl):,} slates)", flush=True)


if __name__ == "__main__":
    main()
