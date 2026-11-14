#!/usr/bin/env python3
"""#95 L1 stage 2: the pre-registered gate (PREREG.md). Paired chosen rate of each scorer's pick on held-out pooled
events (time split), user bootstrap + seed variance, select / confirm halves from toolkit/valid.py.

  python phase2/pooled_choice/eval_choice2.py --pooled P.jsonl [--history H.jsonl ...] [--lanea-scores S.csv]
         [--seeds 0,1,2] [--boot 1000] [--test-frac 0.4] [--json OUT.json]

P.jsonl / H.jsonl come from make_pooled.py. --lanea-scores: CSV event_id,item,score (lane A's score for slate items).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(os.path.dirname(HERE))]
import train_choice as TC  # noqa: E402
from toolkit import valid  # noqa: E402

BAR = 0.005


def split_days(pool, test_frac):
    days = sorted(set(TC.day_of(pool["timestamp"])))
    n_te = max(1, math.ceil(test_frac * len(days)))
    if len(days) - n_te < 1:
        raise SystemExit(f"!! only {len(days)} pooled day(s): need >= 2 for a time split")
    return days[:-n_te], days[-n_te:]


def wins(X, s, starts, gid):
    """Per-event chosen indicator of the scorer's pick (1/|argmax| on ties)."""
    m = np.maximum.reduceat(s, starts)[gid]
    top = s >= m - 1e-12
    n = np.add.reduceat(top.astype(float), starts)
    return np.add.reduceat((top & (X["clicked"].to_numpy() == 1)).astype(float), starts) / n


def auc_parts(X, s, starts, gid):
    """Per-event within-slate AUC numerator / denominator (chosen vs each other item)."""
    y = X["clicked"].to_numpy()
    sc = np.add.reduceat(np.where(y == 1, s, 0.0), starts)[gid]
    o = y == 0
    w = np.where(sc > s, 1.0, np.where(sc == s, 0.5, 0.0))
    num = np.add.reduceat(np.where(o, w, 0.0), starts)
    den = np.add.reduceat(o.astype(float), starts)
    return num, den


def run(pool_path, hist_paths=(), lanea_scores=None, seeds=(0, 1, 2), n_boot=1000, test_frac=0.4, log=print):
    t0 = time.time()
    pool = TC.load_events([pool_path])
    hist = TC.load_events(list(hist_paths)) if hist_paths else pool.iloc[:0]
    tr_days, te_days = split_days(pool, test_frac)
    Xtr = TC.build(hist, pool, tr_days)
    Xte = TC.build(hist, pool, te_days)
    assert Xtr["timestamp"].max() < min(te_days), "leak: a train event inside the test days"
    n_te_all = int((TC.day_of(pool["timestamp"]) >= min(te_days)).sum())
    log(f"train days {len(tr_days)}: {Xtr.event_id.nunique():,} clicked events, {len(Xtr):,} rows; test days "
        f"{len(te_days)}: {Xte.event_id.nunique():,} clicked of {n_te_all:,} events, {len(Xte):,} rows; "
        f"median slate {Xte.groupby('event_id').size().median():.0f} ({time.time() - t0:.0f}s)")
    k = TC.fit_k(Xtr)
    log(f"offset k (1-D conditional logit on log dctr, train) = {k:.3f}")
    st, gid = TC.group_index(Xte["event_id"].to_numpy())
    ev = Xte.iloc[st][["event_id", "user_id", "slate_size"]].reset_index(drop=True)

    S = {"DCTR": Xte["dctr"].to_numpy()}
    members = {"BLEND": [], "CHOICE": [], "CONTROL": []}
    iters = {kk: [] for kk in members}
    for sd in seeds:
        for name, kk, sh in (("BLEND", k, False), ("CHOICE", None, False), ("CONTROL", k, True)):
            m, it = TC.fit(Xtr, TC.FEATS, sd, k=kk, shuffle=sh)
            members[name].append(TC.margin(m, Xte, TC.FEATS, kk))
            iters[name].append(it)
            if name == "BLEND" and sd == seeds[0]:
                gain = sorted(zip(TC.FEATS, m.feature_importance("gain")), key=lambda z: -z[1])
    log("best iterations: " + "; ".join(f"{kk} {v}" for kk, v in iters.items()) + f" ({time.time() - t0:.0f}s)")
    for name, ms in members.items():
        S[name] = np.mean(ms, 0)

    W = {name: wins(Xte, s, st, gid) for name, s in S.items()}
    Wm = {name: [wins(Xte, s, st, gid) for s in ms] for name, ms in members.items()}
    lanea_kind = None
    if lanea_scores:
        ls = pd.read_csv(lanea_scores, dtype={"event_id": str, "item": str})
        sc = Xte[["event_id", "item"]].merge(ls, on=["event_id", "item"], how="left")["score"]
        cov = sc.notna().groupby(Xte["event_id"].to_numpy()).all().mean()
        if cov < 0.9:
            raise SystemExit(f"!! --lanea-scores cover only {cov:.1%} of test events' slates")
        S["LANEA"] = sc.fillna(-np.inf).to_numpy()
        W["LANEA"] = wins(Xte, S["LANEA"], st, gid)
        lanea_kind = "lane A argmax within the slate (--lanea-scores)"
    else:
        ours = np.add.reduceat(Xte["is_ours"].to_numpy(), st)
        if (ours > 0).mean() >= 0.9:
            W["LANEA"] = np.add.reduceat((Xte["is_ours"] * Xte["clicked"]).to_numpy().astype(float), st)
            W["LANEA"][ours == 0] = np.nan
            lanea_kind = (f"our REALISED offer (--ours; on {(ours > 0).mean():.1%} of test events; a different "
                          f"pick competes with it, so this comparison is conservative for the lever)")
    log(f"LANEA: {lanea_kind or 'n/a (no --ours in make_pooled and no --lanea-scores)'}")

    # ------------------------------------------------------------------ bootstrap over users (+ seed variance)
    ukeys, uix = np.unique(ev["user_id"].to_numpy(), return_inverse=True)
    nU = len(ukeys)
    half = valid.halves(ukeys, valid.SPLIT_SEED)
    rng = np.random.default_rng(1)
    Wb = rng.multinomial(nU, np.ones(nU) / nU, size=n_boot).astype(np.float32)

    def per_user(v):
        ok = ~np.isnan(v)
        return np.bincount(uix[ok], v[ok], nU), np.bincount(uix[ok], None, nU).astype(float)

    def compare(a, b, mask_u=None):
        d = W[a] - W[b]
        num, den = per_user(d)
        if mask_u is not None:
            num, den = num * mask_u, den * mask_u
        point = num.sum() / den.sum()
        bt = (Wb @ num) / np.maximum(Wb @ den, 1e-12)
        se_u = float(bt.std(ddof=1))
        dj = [np.nanmean(wm - W[b]) for wm in Wm[a]] if a in Wm else []
        se_seed2 = float(np.var(dj, ddof=1) / len(dj)) if len(dj) > 1 else 0.0
        return {"delta": float(point), "se_users": se_u, "se_total": math.sqrt(se_u ** 2 + se_seed2),
                "p_better": float((bt > 0).mean()), "members": [float(x) for x in dj]}

    res = {"n_test_clicked": int(len(ev)), "n_test_events": n_te_all, "k": k, "iters": iters,
           "lanea": lanea_kind, "rates": {}, "auc": {}}
    log("chosen rate of the pick on held-out clicked pooled events (all-events rate = x clicked share "
        f"{len(ev) / n_te_all:.3f}):")
    for name, w in W.items():
        res["rates"][name] = float(np.nanmean(w))
        log(f"  {name:8s} {np.nanmean(w):.4f}")
    log("within-slate AUC (secondary):")
    for name, s in S.items():
        n, d = auc_parts(Xte, s, st, gid)
        res["auc"][name] = float(n.sum() / max(d.sum(), 1))
        log(f"  {name:8s} {res['auc'][name]:.4f}")

    def show(tag, r):
        z = r["delta"] / max(r["se_total"], 1e-12)
        log(f"  {tag}: {r['delta']:+.4f} +- {r['se_total']:.4f} (z {z:+.1f}; SE users {r['se_users']:.4f}; "
            f"P(better) {r['p_better']:.2f}; members {', '.join(f'{x:+.4f}' for x in r['members'])})")

    log("DECISION (PREREG.md)")
    c1 = compare("BLEND", "DCTR"); show("BLEND - DCTR (full)", c1)
    sel = compare("BLEND", "DCTR", (half == 0).astype(float)); show("  select half", sel)
    con = compare("BLEND", "DCTR", (half == 1).astype(float)); show("  confirm half", con)
    cc = compare("CONTROL", "DCTR"); show("CONTROL - DCTR", cc)
    ok1 = c1["delta"] >= BAR and c1["delta"] >= 2 * c1["se_total"]
    ok2 = sel["delta"] > 0 and sel["p_better"] >= 0.85 and con["delta"] > 0 and con["p_better"] >= 0.85
    ok4 = cc["delta"] <= 2 * cc["se_total"]
    if "LANEA" in W:
        c3 = compare("BLEND", "LANEA"); show("BLEND - LANEA", c3)
        ok3 = c3["delta"] >= BAR and c3["delta"] >= 2 * c3["se_total"]
        res["blend_lanea"] = c3
    else:
        ok3 = None
    verdict = "PASS" if (ok1 and ok2 and ok4 and ok3 is not False) else "FAIL"
    if verdict == "PASS" and ok3 is None:
        verdict = "PASS (vs dctr only: LANEA n/a)"
    log(f"  => {verdict}  [1 bar vs DCTR: {ok1}; 2 both halves: {ok2}; 3 vs LANEA: {ok3}; 4 control <= 2 SE: {ok4}]")
    res.update(blend_dctr=c1, select=sel, confirm=con, control_dctr=cc, verdict=verdict)

    log("REPORTED ONLY")
    show("CHOICE - DCTR", compare("CHOICE", "DCTR"))
    show("BLEND - CHOICE", compare("BLEND", "CHOICE"))
    if "LANEA" in W:
        show("DCTR - LANEA", compare("DCTR", "LANEA"))
    log(f"  all-events BLEND - DCTR: {c1['delta'] * len(ev) / n_te_all:+.5f}")
    ss = ev["slate_size"].to_numpy()
    for lo, hi in ((1, 3), (4, 6), (7, 9), (10, 10 ** 6)):
        msk = (ss >= lo) & (ss <= hi)
        if msk.sum() >= 50:
            d = W["BLEND"][msk] - W["DCTR"][msk]
            log(f"  slate {lo}-{hi if hi < 10 ** 6 else '+'} ({msk.sum():,} events): BLEND {W['BLEND'][msk].mean():.4f} "
                f"DCTR {W['DCTR'][msk].mean():.4f} diff {d.mean():+.4f}")
    log("  feature gain (BLEND, seed %d): " % seeds[0] + ", ".join(f"{f} {g:.0f}" for f, g in gain))
    log(f"done ({time.time() - t0:.0f}s)")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pooled", required=True)
    ap.add_argument("--history", action="append", default=[])
    ap.add_argument("--lanea-scores")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--test-frac", type=float, default=0.4)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = run(a.pooled, a.history, a.lanea_scores, [int(s) for s in a.seeds.split(",")], a.boot, a.test_frac,
              log=lambda s: print(s, flush=True))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
