"""#91: lane A vs smoothed CTR vs rank-weighted CTR (+ blends, + permuted-rank control) on held-out round-1 slates.
Pre-registered in PREREG.md. Same split, held-out set, lane A path and AUC rule as #86 phase2/appeal/eval_appeal.py
(marsellus), with slate_acc added as the primary metric.

usage: eval_rank.py FULL_INPUT_DIR MARKET_DIR EXTRAS_DIR [seeds]
  env CUT (default 1736294400 = split B) = fit before / hold out from this timestamp;
  env N_PERM (default 0) > 0 adds the PREREG_CONFIRM.md control: mean over permutation seeds 1..N_PERM.
  env STACK=1: PREREG_STACK.md instead (#89 decayed vs #91 rank-weighted vs both, 20-draw stack control).
  MARKET_DIR / EXTRAS_DIR = prepare.py on the input truncated to timestamp < CUT (run_rank.sh does all of it).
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

CUT = 1736294400                                        # 8 Jan 00:00 UTC: fit 6-7 Jan, hold out 8 Jan
K_PLAIN, K_W = 20.0, 5.0


def w_rank(r):
    return np.minimum(1.0, (np.asarray(r, float) + 0.5) / 6.0)


def main():
    full, mk, ex = sys.argv[1:4]
    seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2").split(",")]
    cut = int(os.environ.get("CUT", CUT))
    n_perm = int(os.environ.get("N_PERM", "0"))
    stack = os.environ.get("STACK", "0") == "1"
    ids = json.load(open(os.path.join(ex, "item_ids.json")))
    k2d = {k: i for i, k in enumerate(ids)}
    hist = pl.read_parquet(os.path.join(mk, "history.parquet"))
    assert int(hist["timestamp"].max()) < cut, "MARKET_DIR must be prepared from the input truncated before CUT"
    nI = max(int(hist["item_id"].max()) + 1, len(ids))
    fb = pd.read_json(os.path.join(full, "feedback.jsonl"), lines=True, convert_dates=False)
    fb = fb.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True)
    fb["rank"] = fb.groupby("user_id").cumcount()      # past events only: known at offer time
    tr = fb[fb.timestamp < cut]
    ev = fb[(fb.timestamp >= cut) & fb.clicked_item.notna()].reset_index(drop=True)

    # serving-style click histories (as #86): clicks before the cut, last 50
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

    def ctr(weights, k):
        imp, ck = np.zeros(nI), np.zeros(nI)
        for l, c, w in zip(tr.displayed_items, tr.clicked_item, weights):
            for x in l:
                if x in k2d:
                    imp[k2d[x]] += w
            if c is not None and c == c and c in k2d:
                ck[k2d[c]] += w
        m = ck.sum() / imp.sum()
        return (ck + k * m) / (imp + k)

    def lg(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    rng = np.random.default_rng(1)
    rk = tr["rank"].to_numpy()
    c20 = ctr(np.ones(len(tr)), K_PLAIN)
    c5 = ctr(np.ones(len(tr)), K_W)
    cw = ctr(w_rank(rk), K_W)
    cwp = ctr(w_rank(rng.permutation(rk)), K_W)
    cwps = [ctr(w_rank(np.random.default_rng(sd).permutation(rk)), K_W) for sd in range(1, n_perm + 1)]
    print(f"cut {cut}: fit events {len(tr):,} (rank weight mean {w_rank(rk).mean():.3f}), "
          f"held-out clicked slates {len(ev):,}, permutation draws {n_perm}")

    LA = []
    for sd in seeds:
        t = time.time()
        mdl = vo.fit_model(hist, [], nI, seed=sd)
        LA.append(lg(np.asarray(mdl.score(hs, cand), float)))
        print(f"seed {sd}: lane A fit+score {time.time() - t:.0f}s", flush=True)
    A = np.mean(LA, 0)
    at = lambda c: lg(c[np.maximum(cand, 0)])  # noqa: E731
    S = {"A": A, "R20": at(c20), "R5": at(c5), "Rw": at(cw), "Rw_perm": at(cwp),
         "B1": A + at(c20), "Bw": A + at(cw), "Bw_perm": A + at(cwp)}
    if stack:                                          # PREREG_STACK.md; decay as #89 phase2/dctr/eval_dctr.py
        tend = float(tr.timestamp.max())
        dec = np.exp(-(tend - tr.timestamp.to_numpy(float)) / (48.0 * 3600.0))
        S["Bd"] = A + at(ctr(dec, K_PLAIN))
        S["Bwd"] = A + at(ctr(w_rank(rk) * dec, K_W))
        S["Bwd_k20"] = A + at(ctr(w_rank(rk) * dec, K_PLAIN))
        cwdps = [ctr(w_rank(np.random.default_rng(sd).permutation(rk)) * dec, K_W) for sd in range(1, 21)]

    ukeys = pd.Index(sorted(ev.user_id.unique()))
    uu = ukeys.get_indexer(ev.user_id)
    nU = len(ukeys)
    has = (cand == clk[:, None]).any(1)
    ci = np.argmax(cand == clk[:, None], 1)
    tie = np.random.default_rng(0).random(cand.shape) * 1e-9

    def per_user(sc):
        sc = np.where(cand >= 0, sc, -np.inf)
        auc_w, auc_t, acc_w, acc_t = (np.zeros(nU) for _ in range(4))
        x = sc[np.arange(len(ev)), ci]
        for j in range(K):
            other = has & (j != ci) & (cand[:, j] >= 0)
            win = np.where(x > sc[:, j], 1.0, np.where(x == sc[:, j], 0.5, 0.0))
            np.add.at(auc_w, uu[other], win[other])
            np.add.at(auc_t, uu[other], 1.0)
        hit = (np.where(np.isfinite(sc), sc + tie, -np.inf).argmax(1) == ci).astype(float)
        np.add.at(acc_w, uu[has], hit[has])
        np.add.at(acc_t, uu[has], 1.0)
        return auc_w, auc_t, acc_w, acc_t

    P = {k: per_user(v) for k, v in S.items()}
    if n_perm:                                         # per-user counts averaged over the permutation draws
        draws = [per_user(at(c)) for c in cwps]
        P["Rw_perm20" if n_perm == 20 else f"Rw_perm{n_perm}"] = tuple(np.mean([d[i] for d in draws], 0) for i in range(4))
    if stack:
        draws = [per_user(A + at(c)) for c in cwdps]
        P["Bwd_perm20"] = tuple(np.mean([d[i] for d in draws], 0) for i in range(4))
    us = np.flatnonzero(P["A"][1] > 0)
    W = np.random.default_rng(0).multinomial(len(us), np.ones(len(us)) / len(us), size=1000)
    bt = {(k, m): (W @ p[2 * m][us]) / (W @ p[2 * m + 1][us]) for k, p in P.items() for m in (0, 1)}
    print(f"held-out clicked slates scored {int(has.sum()):,}, users {len(us):,}")
    print(f"  {'score':8s} {'slate_acc':>9s} {'AUC':>7s}")
    for k, p in P.items():
        print(f"  {k:8s} {p[2][us].sum() / p[3][us].sum():9.4f} {p[0][us].sum() / p[1][us].sum():7.4f}")

    def cmp(a, b, tag=""):
        out = []
        for m, nm in ((1, "slate_acc"), (0, "AUC")):
            d = bt[(a, m)] - bt[(b, m)]
            out.append(f"{nm} {d.mean():+.4f} +- {d.std():.4f} (z {d.mean() / d.std():+.1f})")
        print(f"  {a:>7s} - {b:<7s} {' | '.join(out)} {tag}")
        return bt[(a, 1)] - bt[(b, 1)]

    if stack:
        print("decision rules (PREREG_STACK.md; slate_acc decides; each must hold on BOTH splits):")
        h = cmp("Bw", "Bd", "<- rule 1 head to head: #91 better iff > +2 SE, #89 better iff < -2 SE")
        s1 = cmp("Bwd", "Bw", "<- rule 2a: > 2 SE")
        s2 = cmp("Bwd", "Bd", "<- rule 2b: > 2 SE")
        c3 = cmp("Bwd", "Bwd_perm20", "<- rule 3 stack control: > 2 SE")
        print("reported:")
        for a, b in (("Bd", "B1"), ("Bw", "B1"), ("Bwd", "B1"), ("Bwd_k20", "Bwd"), ("B1", "A")):
            cmp(a, b)
        z = lambda d: d.mean() / d.std()  # noqa: E731
        r1 = "#91 better" if z(h) > 2 else ("#89 better" if z(h) < -2 else "tie")
        print(f"SPLIT VERDICT (cut {cut}): rule 1 {r1}; rule 2 {'pass' if z(s1) > 2 and z(s2) > 2 else 'fail'}; "
              f"rule 3 {'pass' if z(c3) > 2 else 'fail'}")
        return
    pk = "Rw_perm20" if n_perm == 20 else f"Rw_perm{n_perm}"
    print(f"decision rules ({'PREREG_CONFIRM.md' if n_perm else 'PREREG.md'}; slate_acc decides):")
    d1 = cmp("Bw", "A", "<- rule 1: PASS iff >= +0.010 and > 2 SE")
    d2 = cmp("Bw", "B1", "<- rule 2: replace #86's CTR iff > 2 SE")
    if n_perm:
        d3 = cmp("Rw", pk, "<- rule 3 control: > 2 SE")
    else:
        d3 = cmp("Rw_perm", "R5", "<- rule 3 control: within 0 +- 1 SE")
    print("reported:")
    for a, b in ((("Rw_perm", "R5"),) if n_perm else ()) + (("Rw", "R20"), ("Rw", "R5"), ("Rw", "A"), ("B1", "A"),
                                                             ("Bw_perm", "B1")):
        cmp(a, b)
    ok3 = d3.mean() > 2 * d3.std() if n_perm else abs(d3.mean()) <= d3.std()
    r1 = d1.mean() >= 0.010 and d1.mean() > 2 * d1.std()
    r2 = d2.mean() > 2 * d2.std()
    v1 = "void" if not ok3 else ("PASS" if r1 else "FAIL")
    v2 = "void" if not ok3 else ("REPLACE #86 CTR" if r2 else ("no change" if d2.mean() >= 0 else "weighting hurts in blend"))
    print(f"VERDICT: control {'OK' if ok3 else 'FAILED (rules 1-2 void)'}; rule 1 {v1}; rule 2 {v2}")


if __name__ == "__main__":
    main()
