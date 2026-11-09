#!/usr/bin/env python3
"""Lane A self-test on make_synth data (pre-registered protocol in README.md).

    python make_synth.py --out DIR --users 3000 --items 2000 [--seed S]
    python phase2/offer/test_offer.py --data DIR [--k 50]

Fits on train.csv only; evaluates on the evaluation events. truth.npz is read ONLY to simulate the listener.
"""
import argparse
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402
from toolkit.valid import AUC  # noqa: E402


def unit_checks():
    rng = np.random.default_rng(1)
    ke, te = rng.integers(0, 5, 300), rng.integers(0, 50, 300)
    kq, tq = rng.integers(0, 5, 100), rng.integers(0, 50, 100)
    brute = np.array([np.sum((ke == a) & (te < b)) for a, b in zip(kq, tq)])
    assert (offer.asof_count(ke, te, kq, tq) == brute).all(), "asof_count"
    H, _ = offer.pad_histories([[(3, 10, 1), (4, 5, 1), (7, 7, 0)], []], cap=4)
    assert H.tolist() == [[-1, -1, 4, 3], [-1, -1, -1, -1]], H
    s = np.array([[0.2, 0.5, -np.inf], [0.3, 0.1, 0.2]])
    c = np.array([[5, 6, -1], [7, 8, 9]])
    assert offer.policy(s, c).tolist() == [6, 7]
    rp = np.array([[0, 1.0, 0], [1.0, 0, 0]])
    assert offer.policy(s, c, rp, rival_w=0.9).tolist() == [5, 9]
    print("unit checks: ok")


def event_matrix(rows, ev):
    o = np.lexsort((np.arange(len(rows.event)), rows.event))
    sz = np.bincount(rows.event, minlength=len(rows.ev_ts))
    assert (sz == sz[0]).all(), "test assumes equal slate sizes"
    return rows.item[o].reshape(-1, sz[0])[ev], rows.clicked[o].reshape(-1, sz[0])[ev]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--lib", default="auto", choices=["auto", "cat", "xgb", "lgb"])
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--extra", default=",".join(offer.EXTRA_DEFAULT), help="feature groups, comma-separated")
    a = ap.parse_args()
    unit_checks()
    D = a.data
    t = time.time()
    L = offer.load_phase1([f"{D}/train.csv", f"{D}/evaluation.csv"],
                          labels={f"{D}/evaluation.csv": f"{D}/eval_labels.csv"})
    tr, te = L.rows
    print(f"loaded {len(tr.ev_ts):,} train events, {len(te.ev_ts):,} eval events, {tr.n_users:,} users, "
          f"{tr.n_items:,} items ({time.time() - t:.0f}s)")
    cut = int(te.ev_ts.min())
    assert tr.ev_ts.max() < cut

    t = time.time()
    m = offer.OfferModel(lib=a.lib, device=a.device, extra=[g for g in a.extra.split(",") if g]).fit(tr, t_end=cut)
    fit_s = time.time() - t
    offer.set_model(m)
    with tempfile.TemporaryDirectory() as td:
        m.save(f"{td}/m.pkl")
        m2 = offer.OfferModel.load(f"{td}/m.pkl")

    # ---------------- (a) AUC on held-out slates
    ev = np.arange(len(te.ev_ts))
    # v2: whole as-of histories (train clicks + shown-not-clicked impressions + the eval history field; eval labels
    # unused). Their last 20 clicks equal histories_from_rows(te), so v1 features are unchanged.
    clicks, negs = offer.logs_from_rows(tr, te)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    h20 = offer.histories_from_rows(te, ev)
    assert all([e[0] for e in h if e[2] == 1][-20:] == [e[0] for e in g] for h, g in zip(hs[:300], h20[:300]))
    slate, y = event_matrix(te, ev)
    p = offer.score(hs, slate)
    assert np.allclose(p, m2.score(hs, slate)), "save/load changed scores"
    hbe = m._hb(hs)
    f = m._features(m.st, hbe, slate)
    auc = {"score()": AUC(y.ravel(), p.ravel())(),
           "aff_mean": AUC(y.ravel(), np.nan_to_num(f["aff_mean"], nan=-9))(),
           "popularity": AUC(y.ravel(), m.st["clk"][slate].ravel())()}
    lab = np.loadtxt(f"{D}/eval_labels.csv", delimiter=",", skiprows=1, usecols=(1, 2))
    auc["Bayes (p_true)"] = AUC(lab[:, 0], lab[:, 1])()
    print("\n(a) held-out AUC:", "  ".join(f"{k} {v:.4f}" for k, v in auc.items()))
    padded = slate.copy(); padded[:, -1] = -1
    assert np.isneginf(offer.score(hs[:5], padded[:5])[:, -1]).all()

    # ---------------- (b) listener simulation (truth used ONLY here)
    T = np.load(f"{D}/truth.npz")
    beta, gamma = float(T["params"][0]), float(T["params"][1])
    uidx = {s: k for k, s in enumerate(T["user_id"])}
    iidx = {s: k for k, s in enumerate(T["item_id"])}
    Ut = T["U"][[uidx[s] for s in L.user_ids[te.ev_user]]]               # (n, d) per eval event
    cu = T["cu"][[uidx[s] for s in L.user_ids[te.ev_user]]]
    Vt = T["V"][[iidx[s] for s in L.item_ids]]                            # dense item id -> true vector
    assert (T["item_id"][[iidx[s] for s in L.item_ids]] == L.item_ids).all()
    H, _ = offer.pad_histories(hs)
    n = len(hs)

    def util(items):                                                     # items (n,) -> true utility
        rep = (H == items[:, None]).any(1)
        return beta * np.einsum("nd,nd->n", Ut, Vt[items]) + gamma * rep

    t = time.time()
    cand = offer.candidates(hs, a.k)
    sc = offer.score(hs, cand)
    ours = offer.policy(sc, cand)
    serve_s = time.time() - t
    pop_item = m.st["pop_order"][0]
    last = np.where(H[:, -1] >= 0, H[:, -1], pop_item)
    aff = cand[np.arange(n), np.argmax(np.where(cand >= 0, m._features(m.st, hbe, cand)["aff_mean"].reshape(cand.shape), -9), 1)]
    rng = np.random.default_rng(0)
    full = beta * Ut @ Vt.T
    full[np.arange(n)[:, None].repeat(H.shape[1], 1)[H >= 0], H[H >= 0]] += gamma
    pol = {"ours": ours, "aff-argmax": aff, "popular": np.full(n, pop_item), "re-offer-last": last,
           "random": rng.integers(0, tr.n_items, n), "oracle": np.argmax(full, 1)}
    solo = {k: 1 / (1 + np.exp(cu - util(v))) for k, v in pol.items()}
    se = lambda x: x.std(ddof=1) / np.sqrt(len(x))   # noqa: E731
    print(f"\n(b) solo chosen rate over {n:,} held-out users (expected prob., mean +- SE):")
    for k, v in solo.items():
        print(f"    {k:14s} {v.mean():.4f} +- {se(v):.4f}")
    for k in ("popular", "re-offer-last", "aff-argmax"):
        d = solo["ours"] - solo[k]
        print(f"    ours - {k:14s} {d.mean():+.4f} +- {se(d):.4f}  (z {d.mean() / se(d):.1f})")
    in_cand = np.mean([(cand[r] == pol["oracle"][r]).any() for r in range(n)])
    print(f"    oracle item inside our {a.k} candidates: {in_cand:.3f};  ours == re-offer-last: "
          f"{np.mean(ours == last):.3f}; ours in history: {np.mean((H == ours[:, None]).any(1)):.3f}")

    def market(offers):
        """offers: list of (n,) items -> list of (n,) expected share per agent (duplicates split the item)."""
        O = np.stack(offers, 1)
        Z = np.stack([util(O[:, j]) for j in range(O.shape[1])], 1)
        mult = (O[:, :, None] == O[:, None, :]).sum(2)
        denom = np.exp(cu) + (np.exp(Z) / mult).sum(1)                  # each distinct item counted once
        return [np.exp(Z[:, j]) / mult[:, j] / denom for j in range(O.shape[1])]

    print("\n(b) market of 3 (ours, popular, re-offer-last): mean share per agent")
    for tag, mine in (("ours", ours), ("ours+rival-penalty", None)):
        if mine is None:
            rp = ((cand == pop_item) | (cand == last[:, None])).astype(float)
            mine = offer.policy(sc, cand, rp, rival_w=0.5)
        sh = market([mine, pol["popular"], last])
        print(f"    {tag:20s} ours {sh[0].mean():.4f} +- {se(sh[0]):.4f} | popular {sh[1].mean():.4f} | "
              f"re-offer-last {sh[2].mean():.4f} | none {1 - sum(s.mean() for s in sh):.4f}")
    sh = market([pol["oracle"], pol["popular"], last])
    print(f"    {'oracle (bound)':20s} ours {sh[0].mean():.4f}")

    # ---------------- (c) timing
    big = hs * max(1, 20000 // n)
    t = time.time()
    c = offer.candidates(big, a.k); s = offer.score(big, c); offer.policy(s, c)
    dt = time.time() - t
    print(f"\n(c) timing: fit {fit_s:.1f}s; serve {len(big):,} users (k={a.k}) in {dt:.1f}s = {len(big) / dt:,.0f} users/s "
          f"(first pass {n / serve_s:,.0f} users/s)")


if __name__ == "__main__":
    main()
