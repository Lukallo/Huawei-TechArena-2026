#!/usr/bin/env python3
"""Round-2 input (cumulative feedback incl. the round-1 POOLED slates of 9-13 Jan): lane A LightGBM vs the rules the
team ships, on held-out pooled slates. Split: catboost_run's 80/20 by event time (test = 12-13 Jan, all pooled).
Test histories from the TRAINING period only (as at serving: no feedback from inside the prediction window).
  python phase2/probes/2026-11-14_round2_gbdt/pooled.py <round-2 input dir> [seed] [8020|day13]
Scorers per (user, item) on each test slate:
  lgb      OfferModel shipped defaults (standard regime here)
  ctr      smoothed item CTR, prior 20, training period
  mode2    user's past-click count of the item (training period) + 1e-3 * ctr tie-break (the shipped re-offer rule
           ranks the user's most-clicked valid past click first; non-past-clicked items fall back to CTR)
  lgb+m2   lgb, but any item the user clicked before goes first (by count), i.e. mode 2 with the booster as fallback
Control: permuted item ids in the training period (lgb), must be ~0.5.
Metric: within-slate AUC and slate_acc on one-click test slates, paired vs lgb, 1,000-resample user bootstrap; split
by whether the slate contains one of the user's past-clicked items."""
import os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT]
import offer, catboost_run as R  # noqa


def metrics(score, S, C, rng):
    ok = S >= 0; auc = np.empty(len(S)); acc = np.empty(len(S))
    for r in range(len(S)):
        k = np.flatnonzero(ok[r]); pos = score[r, C[r]]; neg = score[r, k[k != C[r]]]
        auc[r] = ((pos > neg) + 0.5 * (pos == neg)).mean()
        acc[r] = float(k[np.argmax(score[r, k] + 1e-9 * rng.random(len(k)))] == C[r])
    return auc, acc


def main():
    rows, *_ = R.load(sys.argv[1])
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    split = sys.argv[3] if len(sys.argv) > 3 else "8020"           # 8020 | day13 (test = 13 Jan UTC only)
    rng = np.random.default_rng(seed)
    evs = np.argsort(rows.ev_ts, kind="stable")
    cut = 1736726400 if split == "day13" else int(rows.ev_ts[evs[int(0.8 * len(evs))]])
    print(f"seed {seed}, split {split}, cut {cut}")
    tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut)); te = rows.subset_events(np.flatnonzero(rows.ev_ts >= cut))
    clicks, negs = offer.logs_from_rows(tr, None)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te); keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
    S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]; hk = [hs[i] for i in keep]; ok = S >= 0
    m = offer.OfferModel(lib="lgb", device="cpu", seed=seed).fit(tr, t_end=cut)
    lgb = np.where(ok, np.nan_to_num(m.score(hk, S), nan=0, neginf=-1), -np.inf)
    imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
    clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    g = clk.sum() / imp.sum(); ctr_i = (clk + 20 * g) / (imp + 20)
    Si = np.where(ok, S, 0); ctr = np.where(ok, ctr_i[Si], -np.inf)
    # past-click counts per (user, item) from the training period
    c1 = tr.clicked == 1
    pc = {}
    for u, i in zip(tr.ev_user[tr.event[c1]], tr.item[c1]):
        pc[(int(u), int(i))] = pc.get((int(u), int(i)), 0) + 1
    cnt = np.array([[pc.get((int(u), int(i)), 0) if i >= 0 else 0 for i in s] for u, s in zip(users, S)], float)
    mode2 = np.where(ok, cnt + 1e-3 * ctr_i[Si], -np.inf)
    lgbm2 = np.where(ok, np.where(cnt > 0, 10 + cnt, 0) + np.clip(lgb, 0, 1), -np.inf)
    has_pc = (cnt > 0).any(1); clicked_pc = cnt[np.arange(len(S)), C] > 0
    print(f"test pooled slates (one click, >= 2 items): {len(S):,}; users {len(np.unique(users)):,}; slates with a "
          f"user's past-clicked item {has_pc.mean():.3f}; the clicked item was a past click in {clicked_pc.mean():.3f} "
          f"of all slates ({clicked_pc[has_pc].mean():.3f} of those with one)")
    # control: permuted training item ids
    perm = np.random.default_rng(0).permutation(rows.n_items); in_tr = rows.ev_ts[rows.event] < cut
    r2 = R.rows_from_long(rows.event, rows.ev_user[rows.event], np.where(in_tr, perm[rows.item], rows.item),
                          rows.ev_ts[rows.event], rows.clicked.astype(np.int64), rows.n_users, rows.n_items)
    tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut)); te2 = r2.subset_events(np.flatnonzero(r2.ev_ts >= cut))
    ctl = R.slate_auc(offer.OfferModel(lib="lgb", device="cpu").fit(tr2, t_end=cut), tr2, te2, query_hist=False)
    print(f"control (permuted training item ids, lgb): within-slate AUC {ctl.mean():.4f} +- {ctl.std(ddof=1) / np.sqrt(len(ctl)):.4f}")
    M = {k: metrics(v, S, C, rng) for k, v in (("lgb", lgb), ("ctr", ctr), ("mode2", mode2), ("lgb+m2", lgbm2))}
    uu, inv = np.unique(users, return_inverse=True); dr = rng.integers(0, len(uu), (1000, len(uu)))

    def se(d, mask):
        d = np.where(mask, d, 0.0); n = np.bincount(inv, weights=mask.astype(float)); s = np.bincount(inv, weights=d)
        return s.sum() / n.sum(), (s[dr].sum(1) / np.maximum(n[dr].sum(1), 1)).std()
    for seg, mask in (("all", np.ones(len(S), bool)), ("with a past click", has_pc), ("no past click", ~has_pc)):
        print(f"-- {seg}: {mask.sum():,} slates")
        for k, (auc, acc) in M.items():
            line = f"   {k:<7} slateAUC {auc[mask].mean():.4f} slate_acc {acc[mask].mean():.4f}"
            if k != "lgb":
                da, sa = se(auc - M["lgb"][0], mask); dc, sc = se(acc - M["lgb"][1], mask)
                line += f" | vs lgb: AUC {da:+.4f}+-{sa:.4f} (z {da / sa:+.1f}), acc {dc:+.4f}+-{sc:.4f} (z {dc / sc:+.1f})"
            print(line, flush=True)
    print("top features:", ", ".join(f"{n} {gn:.0f}" for n, gn in __import__("toolkit.gbdt", fromlist=["x"]).importance(m.gbdt, m.features, top=8)))


if __name__ == "__main__":
    main()
