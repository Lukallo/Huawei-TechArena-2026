"""#89: time-decayed item CTR (dctr) vs plain smoothed CTR inside the appeal blend, held-out round-1 slates.
See PREREG.md. Fit/test identical to phase2/appeal/eval_appeal.py (marsellus), whose setup this copies.

usage: python phase2/dctr/eval_dctr.py FULL_INPUT_DIR MARKET_DIR EXTRAS_DIR [seeds]
  FULL_INPUT_DIR  round-1 input (feedback.jsonl, catalog.csv, x_pred.csv)
  MARKET_DIR / EXTRAS_DIR  prepare.py output on the same input with feedback cut to t < 8 Jan 00:00 UTC
                  (make_cut_input.py writes that input)
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

R0 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R0, os.path.join(R0, "phase2", "offer"), os.path.join(R0, "phase2", "market", "agents"),
                os.path.join(R0, "venue", "agents"), os.path.join(R0, "venue")]
import polars as pl  # noqa: E402
import venue_offer as vo  # noqa: E402

CUT = 1736294400            # 8 Jan 2025 00:00 UTC: fit before, test on
N_PRIOR = 20.0
TAU_H = 48.0
POOL = 300
B = 1000


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def item_rates(imp_items, imp_ts, imp_clk, n_items, tau_h=None, t_end=None):
    """Smoothed CTR per dense item. tau_h=None -> plain (every impression weight 1)."""
    w = np.ones(len(imp_items)) if tau_h is None else np.exp(-(t_end - imp_ts) / (tau_h * 3600.0))
    sw = np.bincount(imp_items, weights=w, minlength=n_items)
    sc = np.bincount(imp_items, weights=w * imp_clk, minlength=n_items)
    g = sc.sum() / sw.sum()
    return (sc + N_PRIOR * g) / (sw + N_PRIOR)


def main():
    full, mk, ex = sys.argv[1:4]
    seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]
    ids = json.load(open(os.path.join(ex, "item_ids.json")))
    k2d = {k: i for i, k in enumerate(ids)}
    hist = pl.read_parquet(os.path.join(mk, "history.parquet"))
    nI = max(int(hist["item_id"].max()) + 1, len(ids))
    fb = pd.read_json(os.path.join(full, "feedback.jsonl"), lines=True, convert_dates=False)
    tr = fb[fb.timestamp < CUT]
    ev = fb[(fb.timestamp >= CUT) & fb.clicked_item.notna()].reset_index(drop=True)
    te_all = fb[fb.timestamp >= CUT]

    # impressions in the fit window (one per displayed item; the clicked item is always displayed in round 1)
    II, TT, CC = [], [], []
    for l, c, t in zip(tr.displayed_items, tr.clicked_item, tr.timestamp):
        for x in l:
            if x in k2d:
                II.append(k2d[x]); TT.append(t); CC.append(1.0 if x == c else 0.0)
    II, TT, CC = np.array(II), np.array(TT, float), np.array(CC)
    t_end = float(TT.max())
    rng = np.random.default_rng(0)
    rates = {"ctr": item_rates(II, TT, CC, nI),
             "dctr48": item_rates(II, TT, CC, nI, TAU_H, t_end),
             "dctr24": item_rates(II, TT, CC, nI, 24.0, t_end),
             "dctr72": item_rates(II, TT, CC, nI, 72.0, t_end),
             "dctr48_perm": item_rates(II, rng.permutation(TT), CC, nI, TAU_H, t_end)}
    print(f"fit impressions {len(II):,}, t_end {int(t_end)}, items {nI}", flush=True)

    # held-out clicked slates, serving-style histories (clicks before 8 Jan, last 50)
    H = {}
    for u, c, t in zip(tr.user_id, tr.clicked_item, tr.timestamp):
        if c is not None and c == c and c in k2d:
            H.setdefault(u, []).append((k2d[c], int(t), 1))
    hs = [H.get(u, [])[-50:] for u in ev.user_id]
    K = 3
    cand = np.full((len(ev), K), -1, np.int64)
    for r, l in enumerate(ev.displayed_items):
        for j, x in enumerate(l[:K]):
            cand[r, j] = k2d.get(x, -1)
    clk = np.array([k2d.get(c, -2) for c in ev.clicked_item])

    models, LA = [], []
    for sd in seeds:
        t0 = time.time()
        mdl = vo.fit_model(hist, [], nI, seed=sd)
        models.append(mdl)
        LA.append(lg(np.asarray(mdl.score(hs, cand), float)))
        print(f"seed {sd}: fit+score {time.time() - t0:.0f}s", flush=True)
    A = np.mean(LA, 0)
    ci0 = np.maximum(cand, 0)
    R = {k: lg(v[ci0]) for k, v in rates.items()}
    S = {"A_laneA": A, "ctr_alone": R["ctr"], "dctr48_alone": R["dctr48"]}
    for k in ("ctr", "dctr48", "dctr24", "dctr72", "dctr48_perm"):
        S[f"B1_{k}"] = A + R[k]
    S["B0.5_ctr"], S["B0.5_dctr48"] = A + 0.5 * R["ctr"], A + 0.5 * R["dctr48"]
    S["B2_ctr"], S["B2_dctr48"] = A + 2 * R["ctr"], A + 2 * R["dctr48"]

    ukeys = pd.Index(sorted(ev.user_id.unique()))
    uu = ukeys.get_indexer(ev.user_id)
    nU = len(ukeys)
    okr = np.array([(cand[r] == clk[r]).any() and cand[r].min() >= -1 for r in range(len(ev))])
    cpos = np.argmax(cand == clk[:, None], axis=1)

    def peruser(sc):
        sc = np.where(cand >= 0, sc, -np.inf)
        x = sc[np.arange(len(ev)), cpos]
        w = np.zeros(nU); t = np.zeros(nU)
        for j in range(K):
            m = okr & (j != cpos) & (cand[:, j] >= 0)
            win = np.where(x > sc[:, j], 1.0, np.where(x == sc[:, j], 0.5, 0.0))
            np.add.at(w, uu[m], win[m]); np.add.at(t, uu[m], 1.0)
        return w, t

    Rs = {k: peruser(v) for k, v in S.items()}
    us = np.flatnonzero(Rs["A_laneA"][1] > 0)
    W = np.random.default_rng(1).multinomial(len(us), np.ones(len(us)) / len(us), size=B)
    bt = {k: (W @ w[us]) / (W @ t[us]) for k, (w, t) in Rs.items()}
    print(f"held-out clicked slates {len(ev)}, users {len(us)}")
    for k, (w, t) in Rs.items():
        print(f"  {k:14s} AUC {w[us].sum() / t[us].sum():.4f}")
    out = {}

    def cmp(a, b, tag=None):
        d = bt[a] - bt[b]
        out[tag or f"{a}-{b}"] = (float(d.mean()), float(d.std()))
        print(f"  {a} - {b}: {d.mean():+.4f} +- {d.std():.4f} (z {d.mean() / max(d.std(), 1e-12):.1f})")

    print("DECISION")
    cmp("B1_dctr48", "B1_ctr", "D")
    cmp("B1_dctr48_perm", "B1_ctr", "C")
    D, C = out["D"], out["C"]
    passed = D[0] >= 0.005 and D[0] >= 2 * D[1] and abs(C[0]) <= 2 * C[1]
    print(f"  => {'PASS' if passed else 'FAIL'} (D >= +0.005 and >= 2 SE: {D[0] >= 0.005 and D[0] >= 2 * D[1]}; "
          f"|C| <= 2 SE: {abs(C[0]) <= 2 * C[1]})")
    print("REPORTED ONLY")
    for a, b in (("B1_dctr24", "B1_ctr"), ("B1_dctr72", "B1_ctr"), ("B0.5_dctr48", "B0.5_ctr"),
                 ("B2_dctr48", "B2_ctr"), ("dctr48_alone", "ctr_alone"), ("B1_ctr", "A_laneA")):
        cmp(a, b)

    # ---- safety check: offer concentration on x_pred (proxy pool, see PREREG.md) ----
    print("SAFETY (proxy pool: top-300 fit-window items by clicks, valid at the row's timestamp)")
    x = pd.read_csv(os.path.join(full, "x_pred.csv"), dtype={"rowid": str, "user_id": str})
    x1 = x.sort_values("timestamp").drop_duplicates("user_id").reset_index(drop=True)
    cat = pd.read_csv(os.path.join(full, "catalog.csv"), dtype={"itemID": str})
    clicks = np.bincount(II, weights=CC, minlength=nI)
    incat = np.zeros(nI, bool)
    vf = np.full(nI, np.inf); vt = np.full(nI, -np.inf)
    for k, a, b in zip(cat.itemID, cat.valid_from, cat.valid_to):
        if k in k2d:
            i = k2d[k]; incat[i] = True; vf[i] = a; vt[i] = b if b == b else np.inf
    pool = np.array([i for i in np.argsort(-clicks) if incat[i]][:POOL])
    ts = x1.timestamp.to_numpy(float)
    valid = (vf[pool][None, :] <= ts[:, None]) & (vt[pool][None, :] > ts[:, None])
    hx = [H.get(u, [])[-50:] for u in x1.user_id]
    cpool = np.broadcast_to(pool, (len(x1), len(pool))).copy()
    t0 = time.time()
    Ax = np.mean([lg(np.asarray(m.score(hx, cpool), float)) for m in models], 0)
    print(f"  scored {cpool.size:,} pairs in {time.time() - t0:.0f}s")
    # 8 Jan impressions per item, for the offer-weighted held-out CTR
    eid = te_all.event_id.to_numpy()
    tI, tE, tC = [], [], []
    for e, (l, c) in enumerate(zip(te_all.displayed_items, te_all.clicked_item)):
        for it in l:
            if it in k2d:
                tI.append(k2d[it]); tE.append(e); tC.append(1.0 if it == c else 0.0)
    tI, tE, tC = np.array(tI), np.array(tE), np.array(tC)
    Wb = np.random.default_rng(2).multinomial(len(eid), np.ones(len(eid)) / len(eid), size=B).astype(float)
    imp_b = np.zeros((B, nI)); clk_b = np.zeros((B, nI))
    for j in range(B):
        wj = Wb[j, tE]
        imp_b[j] = np.bincount(tI, weights=wj, minlength=nI)
        clk_b[j] = np.bincount(tI, weights=wj * tC, minlength=nI)
    res = {}
    for name in ("ctr", "dctr48"):
        sc = np.where(valid, Ax + lg(rates[name][pool])[None, :], -np.inf)
        off = pool[np.argmax(sc, axis=1)]
        cnt = pd.Series(off).value_counts()
        n_off = np.bincount(off, minlength=nI).astype(float)
        cov = float(n_off[np.bincount(tI, minlength=nI) > 0].sum() / n_off.sum())
        num = clk_b @ n_off; den = imp_b @ n_off
        owc = num / np.maximum(den, 1e-9)
        res[name] = owc
        print(f"  BLEND({name}): distinct {len(cnt)}, top item {cnt.iloc[0] / len(off):.1%}, "
              f"top-5 {cnt.iloc[:5].sum() / len(off):.1%}, offer-weighted 8 Jan CTR {owc.mean():.4f} +- {owc.std():.4f}, "
              f"coverage {cov:.1%}")
        res[name + "_top"] = cnt.iloc[0] / len(off)
    d = res["dctr48"] - res["ctr"]
    flag_top = res["dctr48_top"] - res["ctr_top"] > 0.10
    flag_ctr = d.mean() < -2 * d.std()
    print(f"  offer-weighted CTR dctr - ctr: {d.mean():+.4f} +- {d.std():.4f}")
    print(f"  => {'FLAG' if (flag_top or flag_ctr) else 'no flag'} (top share +{(res['dctr48_top'] - res['ctr_top']) * 100:.1f} pts "
          f"> 10: {flag_top}; CTR below by > 2 SE: {flag_ctr})")


if __name__ == "__main__":
    main()
