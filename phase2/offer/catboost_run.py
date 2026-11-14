#!/usr/bin/env python3
"""Lane A with CatBoost: train on the first 80 % of a data folder (by time), test on the last 20 %, and write one
recommended item per test user.

    python phase2/offer/catboost_run.py DATA_DIR [--out recs.csv] [--device gpu] [--lib cat] [--train-frac 0.8]

This is a runner, not a new model. The model is offer.OfferModel (candidates + p(click) GBDT + single-offer policy,
see offer.py). toolkit/gbdt.py trains it, with CatBoost forced by --lib cat. On the H100, --device gpu gives
CatBoost task_type=GPU. On any GPU error it falls back to the CPU and logs "[gbdt] cat gpu failed".

DATA_DIR formats, detected in this order:
  * Phase 1: train.csv with history_item_ids / history_timestamps / clicked (make_synth.py, phase1/).
  * Organisers' Phase 2: feedback.jsonl events (event_id, user_id, timestamp, displayed_items, clicked_item), plus
    catalog.csv when present. Read through venue/solution/solution.py, so renamed columns and files are handled by
    editing its COLS / FILES (one column map for the whole repo). With a catalogue, recommendations are restricted
    to items valid at the user's time.

Split: events sorted by time; the first --train-frac go to training, the rest are the test. Test histories are
rebuilt as-of from the training labels + the test events' own history field, so test labels never reach the model.
Reported on the test 20 %:
  * AUC of p(click) over every shown item, and within-slate AUC (the ranking a single offer needs);
  * slate top-1: how often the item the user chose is the model's top item on the slate it was shown, against
    "most clicked in training" and a random pick;
  * offer hit: at each test user's first test event, the single offer (catalogue-valid when there is a
    catalogue) is an item that user clicks later in the test window, against offering the most popular item.
The CSV (--out) holds that offer: user_id, timestamp, item_id, p_click, clicked_in_test.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT]
import offer  # noqa: E402
from toolkit import gbdt, valid  # noqa: E402


def _log(*a):
    print("[catboost_run]", *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------- loading
def load(data_dir):
    """-> (Rows, user keys, item keys, Catalog or None, format name). Item ids are dense ints; with a catalogue,
    dense id j < cat.n is catalogue item j."""
    p1 = os.path.join(data_dir, "train.csv")
    if os.path.exists(p1):
        L = offer.load_phase1([p1])
        return L.rows[0], L.user_ids, L.item_ids, None, "phase1"
    sys.path.insert(0, os.path.join(ROOT, "venue", "solution"))
    import solution as S
    try:
        cat, _ = S.read_catalog(data_dir)
    except Exception as e:                                  # no catalogue: recommend from the events' items
        _log(f"no catalogue ({type(e).__name__}: {e}); offers are not checked for validity")
        cat = None
    evs, info = S.read_events([data_dir])
    if not info["events"]:
        raise SystemExit(f"no train.csv and no events in {data_dir} (looked for {S.FILES['events']}); "
                         "edit FILES / COLS in venue/solution/solution.py")
    keys = list(cat.keys) if cat else []
    idx = dict(cat.index) if cat else {}
    users, E, U, I, T, C = {}, [], [], [], [], []
    for e, (u, t, disp, c) in enumerate(zip(evs["user"], evs["t"].tolist(), evs["displayed"], evs["clicked"])):
        if u is None or t != t:
            continue
        items = list(dict.fromkeys(disp))                   # pooled slate: an item offered by several teams once
        if c is not None and c not in items:
            items.append(c)
        for it in items:
            if it not in idx:
                j = cat.lookup(it) if cat else -1
                idx[it] = j if j >= 0 else len(keys)
                if j < 0:
                    keys.append(it)
            E.append(e); U.append(users.setdefault(u, len(users))); I.append(idx[it])
            T.append(int(t)); C.append(int(it == c))
    rows = rows_from_long(*(np.asarray(x, np.int64) for x in (E, U, I, T, C)), len(users), len(keys))
    _log(f"{info['events']:,} events ({info['duplicates']} duplicate, {info['bad_lines']} bad lines), columns "
         f"{info['cols']}")
    return rows, np.array(list(users), dtype=object), np.array(keys, dtype=object), cat, "phase2"


def rows_from_long(ev, user, item, ts, clicked, n_users, n_items, hist_len=offer.HL):
    """Long table (one row per shown item) -> offer.Rows. Each event's history = the user's last hist_len clicks
    strictly before it, taken from the table itself (same rule as venue/agents/venue_offer.fit_model)."""
    o = np.lexsort((item, ev, ts))
    ev, user, item, ts, clicked = ev[o], user[o], item[o], ts[o], clicked[o]
    ue, first = np.unique(ev, return_index=True)
    first = np.sort(first)                                  # events in time order
    e_id = ev[first]
    emap = np.searchsorted(ue, ev)
    order = np.empty(len(ue), np.int64)
    order[np.searchsorted(ue, e_id)] = np.arange(len(e_id))
    ev_user, ev_ts = user[first], ts[first]
    click_of = {int(e): int(i) for e, i in zip(ev[clicked == 1], item[clicked == 1])}
    hist, hi, ht, ptr = {}, [], [], [0]
    for k, e in enumerate(e_id.tolist()):
        u, t = int(ev_user[k]), int(ev_ts[k])
        h = [x for x in hist.get(u, [])[-hist_len:] if x[1] < t]
        hi += [x[0] for x in h]; ht += [x[1] for x in h]; ptr.append(len(hi))
        if e in click_of:
            hist.setdefault(u, []).append((click_of[e], t))
    return offer.Rows(order[emap], item, clicked.astype(np.int8), ev_user, ev_ts, np.array(ptr),
                      np.array(hi, np.int64), np.array(ht, np.int64), n_users, n_items)


# ------------------------------------------------------------------------------------------------- evaluation
def slates(rows):
    """(n_events, max_slate) item ids (-1 padding) and 0/1 labels."""
    sz = np.bincount(rows.event, minlength=len(rows.ev_ts))
    o = np.lexsort((rows.item, rows.event))
    pos = np.arange(len(o)) - np.repeat(np.r_[0, np.cumsum(sz)[:-1]], sz)
    S = np.full((len(sz), max(int(sz.max()), 1)), -1, np.int64)
    Y = np.zeros(S.shape, np.int8)
    S[rows.event[o], pos] = rows.item[o]
    Y[rows.event[o], pos] = rows.clicked[o] == 1
    return S, Y


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("--out", default="recommendations.csv")
    ap.add_argument("--lib", default="cat", choices=["cat", "xgb", "lgb", "auto"])
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--k", type=int, default=50, help="candidates per user before the single offer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=3000)
    a = ap.parse_args()
    t0 = time.time()

    rows, ukeys, ikeys, cat, fmt = load(a.data)
    lab = np.zeros(len(rows.ev_ts), bool)
    lab[rows.event[rows.clicked >= 0]] = True
    evs = np.flatnonzero(lab)
    evs = evs[np.argsort(rows.ev_ts[evs], kind="stable")]
    cut = int(rows.ev_ts[evs[min(int(a.train_frac * len(evs)), len(evs) - 1)]])
    tr = rows.subset_events(evs[rows.ev_ts[evs] < cut])
    te = rows.subset_events(evs[rows.ev_ts[evs] >= cut])
    _log(f"{fmt}: {len(evs):,} labelled events, {rows.n_users:,} users, {rows.n_items:,} items; train "
         f"{len(tr.ev_ts):,} events ({len(tr.ev_ts) / len(evs):.1%}) before t={cut}, test {len(te.ev_ts):,}")

    m = offer.OfferModel(lib=a.lib, device=a.device, seed=a.seed, max_rounds=a.max_rounds).fit(tr, t_end=cut)
    offer.set_model(m)
    lib, booster = m.gbdt[0], m.gbdt[1]
    ran_on = booster.get_params().get("task_type", "CPU") if lib == "cat" else a.device
    _log(f"trained {lib} on {ran_on}, {m.gbdt[2]} trees, in {time.time() - t0:.0f}s")

    # held-out histories: training labels + the test events' history field, never the test labels
    clicks, negs = offer.logs_from_rows(tr, te)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)

    S, Y = slates(te)
    P = m.score(hs, S)
    ok = S >= 0
    auc = valid.AUC(Y[ok], P[ok])()
    mixed = [r for r in range(len(S)) if 0 < Y[r][ok[r]].sum() < ok[r].sum()]
    wauc = float(np.mean([valid.AUC(Y[r][ok[r]], P[r][ok[r]])() for r in mixed])) if mixed else float("nan")
    one = np.flatnonzero(Y.sum(1) == 1)
    pop = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    pop_s = np.where(ok, pop[np.where(ok, S, 0)] + 1e-9 * np.random.default_rng(a.seed).random(S.shape), -np.inf)
    top1 = (Y[one, np.argmax(P[one], 1)] == 1).mean()
    top1_pop = (Y[one, np.argmax(pop_s[one], 1)] == 1).mean()
    top1_rand = (1.0 / ok[one].sum(1)).mean()

    # one offer per test user, at the user's first test event
    _, fe = np.unique(te.ev_user, return_index=True)
    hs_u = [hs[e] for e in fe]
    t_u = te.ev_ts[fe]
    cand = offer.candidates(hs_u, a.k)
    if cat is not None:                                     # only catalogue items valid at the user's time
        cand = np.where(cat.valid(np.where(cand < cat.n, cand, -1), t_u[:, None]), cand, -1)
    sc = offer.score(hs_u, cand)
    pick = offer.policy(sc, cand)
    p_pick = np.max(np.where(np.isfinite(sc), sc, 0), 1)
    later = {}
    c1 = te.clicked == 1
    for u, i, t in zip(te.ev_user[te.event[c1]], te.item[c1], te.ev_ts[te.event[c1]]):
        later.setdefault(int(u), []).append((int(i), int(t)))
    hit = np.array([any(i == p and t >= tt for i, t in later.get(int(u), ())) for u, p, tt in
                    zip(te.ev_user[fe], pick, t_u)])
    order = np.argsort(-pop, kind="stable")
    if cat is not None:
        pop_pick = [next((int(i) for i in order if i < cat.n and cat.valid1(int(i), float(tt))), -1) for tt in t_u]
    else:
        pop_pick = [int(order[0])] * len(t_u)
    hit_pop = np.array([any(i == p and t >= tt for i, t in later.get(int(u), ())) for u, p, tt in
                        zip(te.ev_user[fe], pop_pick, t_u)])

    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "timestamp", "item_id", "p_click", "clicked_in_test"])
        for u, t, p, q, h in zip(te.ev_user[fe], t_u, pick, p_pick, hit):
            w.writerow([ukeys[u], int(t), ikeys[p] if p >= 0 else "", f"{q:.4f}", int(h)])

    imp = gbdt.importance(m.gbdt, m.features, top=8)
    print(f"\n== {a.data} ({fmt}), {lib} on {ran_on}, train {len(tr.ev_ts):,} / test {len(te.ev_ts):,} events\n"
          f"p(click) AUC            {auc:.4f}   within-slate AUC {wauc:.4f}\n"
          f"slate top-1 (chosen)    {top1:.4f}   most-clicked {top1_pop:.4f}   random {top1_rand:.4f}   "
          f"({len(one):,} test slates with one click)\n"
          f"offer hit (1 per user)  {hit.mean():.4f}   most-popular offer {hit_pop.mean():.4f}   "
          f"({len(fe):,} test users)\n"
          f"top features            " + ", ".join(f"{n} {g:.0f}" for n, g in imp) + "\n"
          f"recommendations         {a.out}   total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
