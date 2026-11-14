#!/usr/bin/env python3
"""Row-gated blend of the shipped lane A LightGBM and smoothed item CTR, round 1 (fit 6-7 Jan, test 8 Jan).

  python phase2/probes/2026-11-14_gated_blend/gated.py data/round-1/phase-2-round-1-input [--refit]

Blend in logit space per (row, item): z = (1 - w) * logit(p_lgb) + w * logit(ctr), w from a grid 0, 0.1 .. 1.
  global : one w for every row
  user   : w per bin of the user's fit-period clicks (0 | 1-2 | 3-5 | 6+)
  item   : w per bin of the ITEM's fit-period impressions (0-9 | 10-29 | 30-59 | 60+), coordinate ascent
  both   : w per (user bin, item bin)
Weights are CROSS-FITTED on the test day: choose on a random half of the users (max mean within-slate AUC), score the
other half, swap; repeated over 5 random user halves and averaged. Nobody's own labels choose their weights.
Reported: within-slate AUC and slate_acc on clicked test slates, paired vs pure LightGBM and vs pure CTR, SE =
1,000-resample user bootstrap. --refit uses the #109 refit (all GBDT rows after early stopping) as the LightGBM.
"""
import argparse, os, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "phase2", "offer"), ROOT, os.path.join(ROOT, "phase2/probes/2026-11-14_gbdt-discovery/learns")]
import offer, catboost_run as R  # noqa
CUT = 1736294400
GRID = np.round(np.arange(0, 1.01, 0.1), 2)
UB = np.array([1, 3, 6]); IB = np.array([10, 30, 60])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def slate_metrics(z, S, C, rng):
    ok = S >= 0; auc = np.empty(len(S)); acc = np.empty(len(S))
    for r in range(len(S)):
        k = np.flatnonzero(ok[r]); pos = z[r, C[r]]; neg = z[r, k[k != C[r]]]
        auc[r] = ((pos > neg) + 0.5 * (pos == neg)).mean()
        acc[r] = float(k[np.argmax(z[r, k] + 1e-9 * rng.random(len(k)))] == C[r])
    return auc, acc


def fast_auc(z, S, C):            # vectorised within-slate AUC (for the weight search)
    ok = S >= 0; pos = z[np.arange(len(S)), C][:, None]
    neg = np.where(ok & (np.arange(S.shape[1])[None] != C[:, None]), 1, 0)
    return (((pos > z) + 0.5 * (pos == z)) * neg).sum(1) / np.maximum(neg.sum(1), 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--refit", action="store_true")
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    rows, *_ = R.load(a.data)
    tr = rows.subset_events(np.flatnonzero(rows.ev_ts < CUT)); te = rows.subset_events(np.flatnonzero(rows.ev_ts >= CUT))
    if a.refit:
        import probe
        m = probe.ProbeModel(flags=("refit",), lib="lgb", device="cpu", seed=a.seed).fit(tr, t_end=CUT)
    else:
        m = offer.OfferModel(lib="lgb", device="cpu", seed=a.seed).fit(tr, t_end=CUT)
    clicks, negs = offer.logs_from_rows(tr, None)          # serving-like: fit-period clicks only
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = R.slates(te)
    keep = np.flatnonzero((Y.sum(1) == 1) & ((S >= 0).sum(1) >= 2))
    S, Y = S[keep], Y[keep]; C = Y.argmax(1); users = te.ev_user[keep]
    P = m.score([hs[i] for i in keep], S)
    imp = np.bincount(tr.item, minlength=rows.n_items).astype(float)
    clk = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    g = clk.sum() / imp.sum(); ctr = (clk + 20 * g) / (imp + 20)
    ok = S >= 0; Si = np.where(ok, S, 0)
    zl = np.where(ok, logit(np.nan_to_num(P, nan=g, neginf=g)), -np.inf); zc = np.where(ok, logit(ctr[Si]), -np.inf)
    nclk_u = np.array([sum(1 for x in hs[i] if x[2] == 1) for i in keep])
    ubin = np.searchsorted(UB, nclk_u, "right")[:, None] * np.ones(S.shape, int)   # per row, broadcast to items
    ibin = np.searchsorted(IB, imp[Si], "right")
    gates = {"global": np.zeros(S.shape, int), "user": ubin, "item": ibin, "both": ubin * 4 + ibin}
    print(f"clicked test slates {len(S):,}, users {len(np.unique(users)):,}; LightGBM {'refit (#109)' if a.refit else 'shipped'}")
    print("user-bin share of slates (fit-period clicks 0 | 1-2 | 3-5 | 6+):", np.round(np.bincount(ubin[:, 0], minlength=4) / len(S), 3))

    def blend(W, gate):
        w = W[gate]; return np.where(ok, (1 - w) * zl + w * zc, -np.inf)

    def choose(gate, idx, nb):
        W = np.full(nb, 0.5)
        for _ in range(3):                                   # coordinate ascent over bins
            for b in range(nb):
                if not (gate[idx] == b).any():
                    continue
                best = max(GRID, key=lambda w: fast_auc(blend(np.where(np.arange(nb) == b, w, W), gate)[idx], S[idx], C[idx]).mean())
                W[b] = best
        return W

    rng = np.random.default_rng(a.seed)
    uu = np.unique(users)
    res = {}
    for name, gate in gates.items():
        nb = int(gate.max()) + 1; zsum = np.zeros(S.shape); Ws = []
        for rep in range(5):
            half = set(rng.permutation(uu)[: len(uu) // 2].tolist()); inA = np.array([u in half for u in users])
            z = np.zeros(S.shape)
            for fit_m, ev_m in ((inA, ~inA), (~inA, inA)):
                W = choose(gate, np.flatnonzero(fit_m), nb); Ws.append(W)
                z[ev_m] = blend(W, gate)[ev_m]
            zsum += np.where(ok, z, 0)
        res[name] = (np.where(ok, zsum / 5, -np.inf), np.round(np.mean(Ws, 0), 2))
    base = {"lgb": zl, "ctr": zc}
    mets = {k: slate_metrics(v, S, C, rng) for k, v in {**base, **{k: v[0] for k, v in res.items()}}.items()}
    uu_, inv = np.unique(users, return_inverse=True); draws = rng.integers(0, len(uu_), (1000, len(uu_))); nu = np.bincount(inv)

    def se(d):
        su = np.bincount(inv, weights=d); return d.mean(), (su[draws].sum(1) / nu[draws].sum(1)).std()
    for k, (auc, acc) in mets.items():
        line = f"{k:<7} slateAUC {auc.mean():.4f}  slate_acc {acc.mean():.4f}"
        for ref in ("lgb", "ctr"):
            if k != ref:
                da, sa = se(auc - mets[ref][0]); dc, sc = se(acc - mets[ref][1])
                line += f" | vs {ref}: AUC {da:+.4f}+-{sa:.4f} (z {da / sa:+.1f}) acc {dc:+.4f}+-{sc:.4f} (z {dc / sc:+.1f})"
        if k in res:
            line += f"  w(CTR) {res[k][1].tolist()}"
        print(line, flush=True)


if __name__ == "__main__":
    main()
