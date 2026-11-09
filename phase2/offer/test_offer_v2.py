#!/usr/bin/env python3
"""Scorer v2 tests: objectives, typed heads, new items, history consistency, back-compat.

    python phase2/offer/test_offer_v2.py                 # unit checks only (no data, ~1 s)
    python phase2/offer/test_offer_v2.py --data DIR      # + typed head and new-item tests on make_synth data

New-item test: 100 items that were played in the last 2 days of train.csv are removed from training (rows and history
entries) and renumbered beyond n_items, so the GBDT has never seen them; the released responses of the last 2 days
(all items) are then passed to observe(). truth.npz is read ONLY to simulate the listener for the offered items.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402
from toolkit.valid import AUC  # noqa: E402


# ------------------------------------------------------------------------------------------------ unit checks


def toy_objectives():
    """One user, three candidates: each objective picks a different item."""
    cand = np.array([[101, 102, 103]])
    P = {"play": np.array([[0.50, 0.20, 0.44]]),
         "replay": np.array([[0.00, 0.25, 0.00]]),
         "skip": np.array([[0.30, 0.05, 0.06]])}
    rival_p = np.array([[0.9, 0.5, 0.0]])                 # rivals very likely offer 101, maybe 102
    picks = {obj: int(offer.policy(P, cand, rival_p=rival_p, objective=obj)[0]) for obj in offer.OBJECTIVES}
    for obj in offer.OBJECTIVES:
        v = offer.objective_values(P, obj, rival_p=rival_p)[0]
        print(f"    {obj:13s} values {np.round(v, 3).tolist()} -> offer {picks[obj]}")
    assert picks == {"accept_rate": 101, "play_value": 102, "choice_share": 103}, picks
    # without rivals choice_share is monotone in p(accept): same pick as accept_rate
    assert offer.policy(P, cand, objective="choice_share")[0] == 101
    print("toy objectives: ok (accept_rate -> 101, play_value -> 102, choice_share -> 103)")


def unit_checks():
    # v1 behaviour of policy (array scores, rival penalty) is unchanged
    s = np.array([[0.2, 0.5, -np.inf], [0.3, 0.1, 0.2]])
    c = np.array([[5, 6, -1], [7, 8, 9]])
    assert offer.policy(s, c).tolist() == [6, 7]
    rp = np.array([[0, 1.0, 0], [1.0, 0, 0]])
    assert offer.policy(s, c, rp, rival_w=0.9).tolist() == [5, 9]
    assert offer.OfferModel.policy(s, c, rp, rival_w=0.9).tolist() == [5, 9]
    # no model set: an all-padding row falls back to the most frequent valid candidate, not -1 (review fix 5c)
    if offer._MODEL is None:
        s2 = np.array([[-np.inf, -np.inf], [0.3, 0.1], [0.2, 0.4]])
        assert offer.policy(s2, np.array([[-1, -1], [7, 8], [7, 9]])).tolist() == [7, 7, 9]
    # reserve_new: exactly round(share * n) users get their best new item, the closest calls first
    s = np.array([[0.5, 0.45], [0.5, 0.1], [0.5, 0.3], [0.5, -np.inf]])
    c = np.array([[1, 900], [2, 901], [3, 902], [4, 903]])
    nw = np.array([[False, True]] * 4)
    assert offer.policy(s, c, is_new=nw, reserve_new=0.5).tolist() == [900, 2, 902, 4]
    assert offer.policy(s, c, is_new=nw, reserve_new=1.0).tolist() == [900, 901, 902, 4]   # row 4: no valid new item
    # HistBatch: interface histories and vectorised logs give the same as-of arrays
    rng = np.random.default_rng(0)
    n = 400
    u, i, t = rng.integers(0, 7, n), rng.integers(0, 30, n), rng.integers(0, 10_000, n)
    r = rng.choice([0, 1, 2, 3], n)
    pos = (r == 1) | (r == 2)
    ev_u, ev_t = np.arange(7), np.full(7, 8000)
    clicks, negs = (u[pos], i[pos], t[pos], r[pos]), (u[~pos], i[~pos], t[~pos], r[~pos])
    a = offer.HistBatch.from_logs(clicks, negs, ev_u, ev_t, cap=16, cap_neg=32)
    hs = [[(int(x), int(y), int(z)) for x, y, z, w in zip(i, t, r, u) if w == uu and y < 8000] for uu in range(7)]
    b = offer.HistBatch.from_histories(hs, cap=16, cap_neg=32)
    # same-timestamp ties may order differently between the two paths: compare per-row multisets
    assert (np.sort(a.C, 1) == np.sort(b.C, 1)).all() and (np.sort(a.N, 1) == np.sort(b.N, 1)).all()
    assert (np.sort(a.CT, 1) == np.sort(b.CT, 1)).all()
    H, _ = offer.pad_histories([[(3, 10, 1), (4, 5, 2), (7, 7, 0), (8, 8, 3)], []], cap=4)
    assert H.tolist() == [[-1, -1, 4, 3], [-1, -1, -1, -1]], H          # replay counts as a click, skip does not
    print("unit checks: ok")
    toy_objectives()


# ------------------------------------------------------------------------------------------------ data tests


def remove_items(rows, new_set, perm, n_items_old):
    """Rows without any row / history entry of the items in new_set; ids renumbered by perm; n_items reduced."""
    keep = ~np.isin(rows.item, new_set)
    hk = ~np.isin(rows.hist_item, new_set)
    cnt = np.add.reduceat(hk.astype(np.int64), rows.hist_ptr[:-1]) if len(hk) else np.zeros(len(rows.ev_ts), np.int64)
    cnt = np.where(np.diff(rows.hist_ptr) > 0, cnt, 0)
    return offer.Rows(rows.event[keep], perm[rows.item[keep]], rows.clicked[keep], rows.ev_user, rows.ev_ts,
                      np.r_[0, np.cumsum(cnt)], perm[rows.hist_item[hk]], rows.hist_ts[hk], rows.n_users, n_items_old)


def renumber(rows, perm, n_items):
    return offer.Rows(rows.event, perm[rows.item], rows.clicked, rows.ev_user, rows.ev_ts, rows.hist_ptr,
                      perm[rows.hist_item], rows.hist_ts, rows.n_users, n_items)


def new_item_test(D, lib):
    L = offer.load_phase1([f"{D}/train.csv", f"{D}/evaluation.csv"], labels={f"{D}/evaluation.csv": f"{D}/eval_labels.csv"})
    tr, te = L.rows
    cut = int(te.ev_ts.min())
    NI = tr.n_items
    rng = np.random.default_rng(7)
    cu, ci, ct = offer.click_log(tr)
    recent = np.unique(ci[ct >= cut - 2 * offer.DAY])
    new_set = np.sort(rng.choice(recent, 100, replace=False))
    old = np.setdiff1d(np.arange(NI), new_set)
    perm = np.empty(NI, np.int64)
    perm[old] = np.arange(len(old)); perm[new_set] = len(old) + np.arange(100)
    inv = np.argsort(perm)                                           # new id -> original dense id
    n_old = len(old)
    tr0 = remove_items(tr, new_set, perm, n_old)
    trR, teR = renumber(tr, perm, NI), renumber(te, perm, NI)
    t = time.time()
    m = offer.OfferModel(lib=lib, device="cpu").fit(tr0, t_end=cut)
    offer.set_model(m)
    print(f"\n[new items] fit without the 100 held-out items ({time.time() - t:.0f}s); n_items {m.n_items} (+100 new)")
    assert m.n_items == n_old
    # before observe(): unseen ids are padding, and candidates/score do not crash on new ids in histories
    hs_probe = [[(n_old + 3, cut - 100, 1), (5, cut - 50, 1)], []]
    cnd = np.array([[n_old + 3, 5], [n_old + 4, 6]])
    p0 = offer.score(hs_probe, cnd)
    assert np.isneginf(p0[:, 0]).all() and np.isfinite(p0[:, 1]).all()
    assert offer.candidates(hs_probe, 10).max() < n_old
    # an empty release is a no-op (review fix 4)
    m.observe([], [], [], [])
    assert m.new.state is None and np.allclose(offer.score(hs_probe, cnd)[:, 1], p0[:, 1])
    # a KNOWN item with no training clicks / impressions is scored by the GBDT, not -inf/NaN (review fix 3)
    x = int(m.st["pop_order"][-1])
    keep = m.st["clk"][x], m.st["imp"][x]
    m.st["clk"][x] = 0; m.st["imp"][x] = 0
    assert m.is_new(np.array([x]))[0] and np.isfinite(offer.score(hs_probe, np.array([[x, 5], [x, 6]]))).all()
    m.st["clk"][x], m.st["imp"][x] = keep
    # released responses: the last 2 days of train.csv, every item (new ids included)
    rel = trR.ev_ts[trR.event] >= cut - 2 * offer.DAY
    rel &= trR.clicked >= 0
    m.observe(trR.ev_user[trR.event[rel]], trR.item[rel], trR.ev_ts[trR.event[rel]], trR.clicked[rel])
    st = m.new.state
    assert st["n_all"] == NI and (st["imp"][n_old:] > 0).all()
    assert m.is_new(np.arange(NI))[n_old:].all() and not m.is_new(np.arange(n_old)).any()
    # a new item the user played is kept in the new-item history and re-offered first (review fix 5a)
    assert n_old + 3 in offer.candidates(hs_probe, 50)[0], "played new item must be a candidate"
    assert np.isfinite(offer.score(hs_probe, np.array([[n_old + 3, 5], [n_old + 4, 6]]))).all()
    # held-out eval events, histories leak-free (train + eval history field); new ids appear in them
    clicks, negs = offer.logs_from_rows(trR, teR)
    hs = offer.histories_from_logs(clicks, negs, teR.ev_user, teR.ev_ts)
    o = np.lexsort((np.arange(len(teR.event)), teR.event))
    slate, y = teR.item[o].reshape(-1, 10), teR.clicked[o].reshape(-1, 10)
    P = offer.score_types(hs, slate)
    p = offer.score(hs, slate)
    isn = slate >= n_old
    assert np.isfinite(p).all(), "every slate item (new ones included) gets a finite score"
    assert np.allclose(P["play"] + P["skip"] + P["replay"], 1)
    pop_new = st["pop"][slate]
    a_new, a_pop = AUC(y[isn], p[isn])(), AUC(y[isn], pop_new[isn])()
    a_all = AUC(y.ravel(), p.ravel())()
    print(f"[new items] eval rows with a new item {int(isn.sum()):,} ({isn.any(1).mean():.1%} of slates); "
          f"AUC within new-item rows: scorer {a_new:.4f} vs recent popularity {a_pop:.4f}; all rows {a_all:.4f}")
    assert a_new > 0.55, "new-item scorer must rank new items better than chance"
    # candidates contain k_new new items; reserve_new forces exactly that share of new offers
    t = time.time()
    cand = offer.candidates(hs, 50)
    sc = offer.score(hs, cand)
    t_serve = time.time() - t
    nn = (cand >= n_old).sum(1)
    assert (nn == m.cfg["k_new"]).all(), np.unique(nn)
    assert np.isfinite(sc[cand >= n_old]).all()
    base = offer.policy(sc, cand)
    res = offer.policy(sc, cand, reserve_new=0.10)
    share0, share1 = np.mean(base >= n_old), np.mean(res >= n_old)
    print(f"[new items] candidates hold {m.cfg['k_new']} new items each; new offers without reserve {share0:.3f}, "
          f"with reserve_new=0.10 {share1:.3f}; serve {len(hs) / t_serve:,.0f} users/s")
    assert share1 >= 0.10 - 1.0 / len(hs) and share1 >= share0
    # listener simulation (truth only here): quality of the chosen new item vs a random new item
    T = np.load(f"{D}/truth.npz")
    beta, gamma = float(T["params"][0]), float(T["params"][1])
    uidx = {s: k for k, s in enumerate(T["user_id"])}
    iidx = {s: k for k, s in enumerate(T["item_id"])}
    Ut = T["U"][[uidx[s] for s in L.user_ids[teR.ev_user]]]
    cuv = T["cu"][[uidx[s] for s in L.user_ids[teR.ev_user]]]
    Vt = T["V"][[iidx[s] for s in L.item_ids[inv]]]                     # renumbered id -> true vector
    Hh = offer.HistBatch.from_histories(hs).H

    def chosen(items):
        z = beta * np.einsum("nd,nd->n", Ut, Vt[items]) + gamma * (Hh == items[:, None]).any(1)
        return 1 / (1 + np.exp(cuv - z))
    best_new = cand[np.arange(len(cand)), np.argmax(np.where(cand >= n_old, sc, -np.inf), 1)]
    rnd_new = rng.integers(n_old, NI, len(cand))
    pop_new_item = n_old + int(np.argmax(st["pop"][n_old:]))
    q = {"scorer's best new item": chosen(best_new), "most played new item": chosen(np.full(len(cand), pop_new_item)),
         "random new item": chosen(rnd_new), "ours (no reserve)": chosen(base), "ours (reserve 0.10)": chosen(res)}
    for k_, v in q.items():
        print(f"    solo chosen, {k_:24s} {v.mean():.4f} +- {v.std(ddof=1) / np.sqrt(len(v)):.4f}")
    assert q["scorer's best new item"].mean() > q["random new item"].mean()
    print("new-item test: ok")


def typed_test(D, lib):
    L = offer.load_phase1([f"{D}/train.csv", f"{D}/evaluation.csv"], labels={f"{D}/evaluation.csv": f"{D}/eval_labels.csv"})
    tr, te = L.rows
    cut = int(te.ev_ts.min())
    clicks, negs = offer.logs_from_rows(tr, te)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    o = np.lexsort((np.arange(len(te.event)), te.event))
    slate, y = te.item[o].reshape(-1, 10), te.clicked[o].reshape(-1, 10)
    mt = offer.OfferModel(lib=lib, device="cpu", heads="typed", replay_mode="history", new_items=False).fit(tr, t_end=cut)
    assert [offer.TYPE_NAMES[c] for c in mt.classes] == ["play", "replay", "skip"], mt.classes
    P = mt.score_types(hs, slate)
    assert np.allclose(P["play"] + P["replay"] + P["skip"], 1)
    mb = offer.OfferModel(lib=lib, device="cpu", new_items=False, n_seeds=2).fit(tr, t_end=cut)
    assert len(mb.gbdt_bag) == 2
    from toolkit import gbdt as G
    Xs = mb._X(mb.st, mb._hb(hs[:50]), slate[:50])
    zb = np.mean([G.predict(g, Xs) for g in mb.gbdt_bag], 0).reshape(50, -1)
    assert np.allclose(mb.score(hs[:50], slate[:50]), 1 / (1 + np.exp(-zb))), "bag = mean of member margins"
    a_t = AUC(y.ravel(), (P["play"] + P["replay"]).ravel())()
    a_b = AUC(y.ravel(), mb.score(hs, slate).ravel())()
    Pb = mb.score_types(hs, slate)
    assert np.allclose(Pb["replay"], 0) and np.allclose(Pb["play"] + Pb["skip"], 1)
    print(f"\n[typed] classes play/replay/skip (replay = click on an item already in the history); held-out AUC of "
          f"P(play)+P(replay) {a_t:.4f} vs binary head {a_b:.4f}")
    cand = mt.candidates(hs, 50)
    Pc = mt.score_types(hs, cand)
    rng = np.random.default_rng(0)
    rp = (rng.random(cand.shape) < 0.05).astype(float)              # a toy rival: 5% of candidates are contested
    rp[:, 0] = 0.8                                                   # ... and it usually offers our first candidate
    picks = {obj: offer.policy(Pc, cand, rival_p=rp, objective=obj) for obj in offer.OBJECTIVES}
    for a in offer.OBJECTIVES:
        for b in offer.OBJECTIVES:
            if a < b:
                print(f"    argmax differs {a} vs {b}: {np.mean(picks[a] != picks[b]):.3f} of users")
    print("typed head test: ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--lib", default="auto")
    a = ap.parse_args()
    unit_checks()
    if a.data:
        new_item_test(a.data, a.lib)
        typed_test(a.data, a.lib)


if __name__ == "__main__":
    main()
