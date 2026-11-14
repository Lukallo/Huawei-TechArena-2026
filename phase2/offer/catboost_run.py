#!/usr/bin/env python3
"""Lane A, CatBoost vs LightGBM vs their blend: train on the first 80 % of a data folder (by time), test on the last
20 %, compare the models on the SAME held-out events, write one recommended item per test user.

    python phase2/offer/catboost_run.py DATA_DIR [--out recs.csv] [--libs cat,lgb] [--no-blend] [--parallel]
                                        [--device gpu] [--require-gpu] [--train-frac 0.8] [--tune N] [--sanity]

A runner, not a new model. Each library gets an offer.OfferModel fitted on the same rows with the same seed, so the
SVD item vectors, co-click tables, candidates and features are identical (checked) and only the GBDT differs.
toolkit/gbdt.py trains it with --device gpu: CatBoost task_type=GPU and XGBoost device=cuda work with the image's
packages; LightGBM device_type=cuda needs the CUDA build (toolkit/lgb_cuda.sh: a side venv, run this script with its
python). Any GPU failure falls back to the CPU; the summary shows where each booster REALLY trained (read from the
booster, see device_of) and --require-gpu stops instead of silently using the CPU. --parallel fits the
libraries at the same time (H100: CatBoost on the GPU next to LightGBM on the CPU; on a CPU-only box it only
oversubscribes the cores).
Blend = one OfferModel whose gbdt_bag holds both boosters: score_raw averages their raw margins (50/50, fixed in
advance, not tuned on the test 20 %), and venue_offer.export_native / load_native store and read a mixed bag
(.cbm + .txt), so a blend ships through the existing zip path.

--tune N (#68): tunes CatBoost on an inner validation slice of the training 80 % only, then runs the PRE-REGISTERED
test (PREREG below, printed first) against the shipped LightGBM on the untouched test 20 %, at two seeds.

DATA_DIR formats, detected in this order:
  * Phase 1: train.csv with history_item_ids / history_timestamps / clicked (make_synth.py, phase1/).
  * Organisers' Phase 2: feedback.jsonl events (event_id, user_id, timestamp, displayed_items, clicked_item), plus
    catalog.csv when present. Read through venue/solution/solution.py, so renamed columns and files are handled by
    editing its COLS / FILES (one column map for the whole repo). With a catalogue, recommendations are restricted
    to items valid at the user's time.

Split: events sorted by time; the first --train-frac go to training, the rest are the test. No test label reaches a
fit. Test HISTORIES (--test-hist): "train" = clicks from the training period only, as at serving (the organisers'
feedback ends before the prediction window); "all" = also the clicks of EARLIER test events (optimistic: +0.007
within-slate AUC on the round-2 input, ~0 on round 1); "auto" (default) = "train" for the organisers' format, "all"
for Phase 1 (whose history field is part of the input at prediction time).
Reported on the test 20 %, per model:
  * AUC of p(click) over every shown item, and within-slate AUC (the ranking a single offer needs);
  * slate top-1: how often the item the user chose is the model's top item on the slate it was shown
    (+ "most clicked in training");
  * offer hit: at each test user's first test event, the single offer (same candidates for every model) is an item
    that user clicks at that event or later in the test window;
  * paired differences vs LightGBM (same slates / users) with standard errors, and how often the models agree.
    Within-slate AUC is the measure to read on the organisers' data (3-item slates, 7.8k catalogue: the offer hit is
    ~0 for every model; coord/notes/2026-11-14_marsellus-to-team_round1-data-facts.md).
At a time when no catalogue item is valid (round 1: the catalogue opens with x_pred, after the feedback), offers
are not filtered and the summary says how many users that was.
The CSV (--out) holds the blend's offer (else the first library's): user_id, timestamp, item_id, p_click,
clicked_in_test, plus item_<model> for every model.
"""
import argparse
import copy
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


def fit_models(tr, cut, libs, a, params=None, seed=None):
    """One OfferModel per GBDT library, same rows / seed, so the SVD vectors, co-click tables and features are
    identical (checked) and only the GBDT differs. --parallel runs the fits in threads (meant for the H100: CatBoost
    on the GPU next to LightGBM on the CPU; on a CPU-only box both fight for the same cores)."""
    def one(lib):
        return lib, offer.OfferModel(lib=lib, device=a.device, seed=a.seed if seed is None else seed,
                                     max_rounds=a.max_rounds, gbdt_params=(params or {}).get(lib)).fit(tr, t_end=cut)
    if a.parallel and len(libs) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(len(libs)) as ex:
            out = dict(ex.map(one, libs))
    else:
        out = dict(map(one, libs))
    ref = out[libs[0]]
    for lib in libs[1:]:
        assert np.array_equal(out[lib].st["V"], ref.st["V"]), "SVD item vectors differ between fits: not a paired test"
    return out


# ------------------------------------------------------------------------------------------------- tuning (#68)
PREREG = ("Tuned CatBoost (--tune) replaces the shipped LightGBM in lane A only if: the config is chosen ONLY on the "
          "inner validation slice (the last 20 % of the training 80 % by time; lane A fitted on the rest), by mean "
          "within-slate AUC; candidate 0 is lane A's default CatBoost config; then the chosen config and the shipped "
          "LightGBM (lane A default parameters) are refitted on the whole training 80 % and evaluated ONCE on the test "
          "20 %. PASS iff paired within-slate AUC (cat - lgb, same test slates) has z >= 2 at --seed AND the same "
          "difference is > 0 when both are refitted with --seed + 1. Otherwise FAIL: LightGBM stays.")
TUNE_SPACE = dict(depth=[4, 5, 6, 7, 8, 10], learning_rate=[0.02, 0.03, 0.05, 0.08, 0.12],
                  lambda_l2=[1, 3, 10, 30, 100], bagging_fraction=[0.7, 0.8, 1.0])
# Random candidates keep feature_fraction 1.0: CatBoost's rsm is CPU-only, so with it a CPU-tuned config would not be
# the GPU model. Candidate 0 is lane A's default AS REGISTERED (PREREG), which has feature_fraction 0.8: on the GPU it
# trains without rsm, so a CPU result for candidate 0 can differ slightly from its GPU twin.


def slate_auc(m, fit_rows, q_rows, query_hist=True):
    """Per-slate within-slate AUC of model m on q_rows (histories as-of from fit_rows + q_rows' history field;
    query_hist=False: from fit_rows only, i.e. no clicks from inside the query period)."""
    clicks, negs = offer.logs_from_rows(fit_rows, q_rows if query_hist else None)
    hs = offer.histories_from_logs(clicks, negs, q_rows.ev_user, q_rows.ev_ts)
    S, Y = slates(q_rows)
    P = m.score(hs, S)
    ok = S >= 0
    return np.array([valid.AUC(Y[r][ok[r]], P[r][ok[r]])() for r in range(len(S))
                     if 0 < Y[r][ok[r]].sum() < ok[r].sum()])


def tune(tr, a):
    """Random search over TUNE_SPACE on the inner split of the training rows. Never sees the test 20 %."""
    evs = np.argsort(tr.ev_ts, kind="stable")
    cut_in = int(tr.ev_ts[evs[int(0.8 * len(evs))]])
    fit_in = tr.subset_events(np.flatnonzero(tr.ev_ts < cut_in))
    va = tr.subset_events(np.flatnonzero(tr.ev_ts >= cut_in))
    rng = np.random.default_rng(a.seed)
    base = offer.OfferModel().gbdt_params                  # lane A default (what --libs cat used before)
    cfgs = [dict(base)]
    seen = set()
    while len(cfgs) < a.tune:
        c = {k: v[rng.integers(len(v))] for k, v in TUNE_SPACE.items()}
        key = tuple(sorted(c.items()))
        if key not in seen:
            seen.add(key)
            cfgs.append(dict(c, feature_fraction=1.0))
    _log(f"tune: {len(cfgs)} configs, inner fit {len(fit_in.ev_ts):,} events < t={cut_in}, validation "
         f"{len(va.ev_ts):,} events")
    res = []
    for k, c in enumerate(cfgs):
        t = time.time()
        m = offer.OfferModel(lib="cat", device=a.device, seed=a.seed, max_rounds=a.max_rounds,
                             gbdt_params=c).fit(fit_in, t_end=cut_in)
        sa = slate_auc(m, fit_in, va, query_hist=a.query_hist)
        res.append((float(sa.mean()), k, c, m.gbdt[2], time.time() - t))
        _log(f"tune {k:>2}: val slateAUC {sa.mean():.4f}  trees {m.gbdt[2]:>4}  {time.time() - t:.0f}s  {c}")
    res.sort(key=lambda r: -r[0])
    return res[0][2], res


def sanity(rows, cut, a):
    """Two controls on the shipped setup (LightGBM, lane A defaults); prints PASS / FAIL per check.
    leak : clicks of every TRAINING slate moved to a random item of the same slate, every history rebuilt from that
           scrambled table (Phase 2 format) -> the test within-slate AUC must be ~0.5 (< 0.52). Higher = test
           information reaches the model somewhere.
    hist : test histories without clicks from inside the test period (the real round has none: feedback ends before
           the prediction window) -> must be within 0.005 of the normal score, else the offline number is optimistic."""
    tr = rows.subset_events(np.flatnonzero(rows.ev_ts < cut))
    te = rows.subset_events(np.flatnonzero(rows.ev_ts >= cut))
    m = offer.OfferModel(lib="lgb", device=a.device, seed=a.seed, max_rounds=a.max_rounds).fit(tr, t_end=cut)
    full, no_q = slate_auc(m, tr, te).mean(), slate_auc(m, tr, te, query_hist=False).mean()
    out = [f"sanity hist: test slateAUC {full:.4f} with in-test-period clicks in histories, {no_q:.4f} without "
           f"-> {'PASS' if abs(full - no_q) < 0.005 else 'FAIL (offline score is optimistic)'}"]
    rng = np.random.default_rng(a.seed)
    y = rows.clicked.astype(np.int64)
    in_tr = rows.ev_ts[rows.event] < cut
    o = np.lexsort((rng.random(len(y)), rows.event))
    sz = np.bincount(rows.event, minlength=len(rows.ev_ts))
    for e0, n in zip(np.r_[0, np.cumsum(sz)[:-1]], sz):
        idx = o[e0:e0 + n]
        if n and in_tr[idx[0]]:
            y[idx] = y[idx][rng.permutation(n)]
    r2 = rows_from_long(rows.event, rows.ev_user[rows.event], rows.item, rows.ev_ts[rows.event], y,
                        rows.n_users, rows.n_items)
    tr2 = r2.subset_events(np.flatnonzero(r2.ev_ts < cut))
    te2 = r2.subset_events(np.flatnonzero(r2.ev_ts >= cut))
    m2 = offer.OfferModel(lib="lgb", device=a.device, seed=a.seed, max_rounds=a.max_rounds).fit(tr2, t_end=cut)
    sa = slate_auc(m2, tr2, te2, query_hist=False)
    out.append(f"sanity leak: scrambled training labels -> test slateAUC {sa.mean():.4f} +- "
               f"{sa.std(ddof=1) / np.sqrt(len(sa)):.4f} -> {'PASS' if sa.mean() < 0.52 else 'FAIL (leak)'}")
    return out


def device_of(m):
    """Where a toolkit.gbdt model REALLY trained, read from the booster: "gpu" or "cpu". (gbdt logs "xgb on gpu"
    even when XGBoost found no GPU and silently trained on the CPU; its config says so.)"""
    lib, b = m[0], m[1]
    if lib == "cat":
        return "gpu" if b.get_params().get("task_type") == "GPU" else "cpu"
    if lib == "lgb":
        return "gpu" if b.params.get("device_type") in ("cuda", "gpu") else "cpu"
    import json
    dev = json.loads(b.save_config())["learner"]["generic_param"].get("device", "cpu")
    return "gpu" if dev.startswith("cuda") or dev == "gpu" else "cpu"


def blend(models, libs):
    """50/50 blend: an OfferModel whose gbdt_bag holds every library's booster. score_raw averages their raw
    margins, and venue_offer.export_native stores a mixed bag, so the blend ships like any lane A model."""
    m = copy.copy(models[libs[0]])
    m.gbdt_bag = [models[lib].gbdt for lib in libs]
    m.gbdt = m.gbdt_bag[0]
    return m


def evaluate(m, hs, S, Y, ok, one, hs_u, cand, t_u, cat, users, later):
    """Per-model numbers on the SAME test slates / users: AUCs, per-event top-1 hit (paired), the per-user offer."""
    P = m.score(hs, S)
    auc = valid.AUC(Y[ok], P[ok])()
    mixed = [r for r in range(len(S)) if 0 < Y[r][ok[r]].sum() < ok[r].sum()]
    per = np.array([valid.AUC(Y[r][ok[r]], P[r][ok[r]])() for r in mixed])      # same slates for every model
    wauc = float(per.mean()) if len(per) else float("nan")
    top1 = (Y[one, np.argmax(P[one], 1)] == 1).astype(float)
    offer.set_model(m)
    sc = offer.score(hs_u, cand)
    pick = offer.policy(sc, cand)
    p_pick = np.max(np.where(np.isfinite(sc), sc, 0), 1)
    hit = np.array([any(i == p and t >= tt for i, t in later.get(int(u), ())) for u, p, tt in zip(users, pick, t_u)])
    return dict(auc=auc, wauc=wauc, per=per, top1=top1, pick=pick, p=p_pick, hit=hit.astype(float))


def paired(d):
    se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return f"{d.mean():+.4f} +- {se:.4f} (z {d.mean() / se if se > 0 else float('nan'):+.1f})"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("data")
    ap.add_argument("--out", default="recommendations.csv")
    ap.add_argument("--libs", default="cat,lgb", help="GBDT libraries, comma-separated (cat, lgb, xgb)")
    ap.add_argument("--no-blend", action="store_true", help="skip the blend of the libraries")
    ap.add_argument("--parallel", action="store_true", help="fit the libraries at the same time (H100)")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--require-gpu", action="store_true", help="stop if any library trained on the CPU")
    ap.add_argument("--test-hist", choices=["auto", "train", "all"], default="auto",
                    help="test histories: train = training-period clicks only (serving-like), all = also earlier "
                         "test events' clicks (optimistic), auto = train for the organisers' format, all for Phase 1")
    ap.add_argument("--sanity", action="store_true",
                    help="also run the leak and history controls (see sanity()); Phase 2 format only")
    ap.add_argument("--tune", type=int, default=0, metavar="N",
                    help="tune CatBoost: N configs (incl. lane A's default) on an inner validation slice, then the "
                         "pre-registered test vs the shipped LightGBM (PREREG); forces --libs cat,lgb")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--k", type=int, default=50, help="candidates per user before the single offer")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rounds", type=int, default=3000)
    a = ap.parse_args()
    libs = [x for x in a.libs.split(",") if x]
    if a.tune:
        libs = ["cat", "lgb"]
        print("PRE-REGISTERED: " + PREREG, flush=True)
    t0 = time.time()

    rows, ukeys, ikeys, cat, fmt = load(a.data)
    a.query_hist = a.test_hist == "all" or (a.test_hist == "auto" and fmt == "phase1")
    _log(f"test histories: {'training period + earlier test events' if a.query_hist else 'training period only'}")
    lab = np.zeros(len(rows.ev_ts), bool)
    lab[rows.event[rows.clicked >= 0]] = True
    evs = np.flatnonzero(lab)
    evs = evs[np.argsort(rows.ev_ts[evs], kind="stable")]
    cut = int(rows.ev_ts[evs[min(int(a.train_frac * len(evs)), len(evs) - 1)]])
    tr = rows.subset_events(evs[rows.ev_ts[evs] < cut])
    te = rows.subset_events(evs[rows.ev_ts[evs] >= cut])
    _log(f"{fmt}: {len(evs):,} labelled events, {rows.n_users:,} users, {rows.n_items:,} items; train "
         f"{len(tr.ev_ts):,} events ({len(tr.ev_ts) / len(evs):.1%}) before t={cut}, test {len(te.ev_ts):,}")

    params, tune_res = None, None
    if a.tune:
        best, tune_res = tune(tr, a)
        params = {"cat": best}
    models = fit_models(tr, cut, libs, a, params)
    ran = {lib: f"{m.gbdt[0]}/{device_of(m.gbdt)}" for lib, m in models.items()}
    _log(f"trained {ran} in {time.time() - t0:.0f}s")
    cpu = [lib for lib, m in models.items() if device_of(m.gbdt) != "gpu"]
    if a.require_gpu and cpu:
        hints = []
        if "lgb" in cpu:
            hints.append("LightGBM needs the CUDA build (toolkit/lgb_cuda.sh, then run this script with its python)")
        if set(cpu) & {"cat", "xgb"}:
            hints.append(f"{sorted(set(cpu) & {'cat', 'xgb'})} found no usable GPU: check nvidia-smi and the CUDA driver "
                         "(the log shows the library's own error)")
        if "lgb" in cpu and not set(cpu) & {"cat", "xgb"}:
            hints.append("or drop it: --libs cat,xgb")
        raise SystemExit(f"--require-gpu: {cpu} trained on the CPU ({ran}). " + "; ".join(hints))
    if len(libs) > 1 and not a.no_blend:
        models["blend"] = blend(models, libs)

    # held-out histories: training labels (+ the test events' own history field with --test-hist all), never the
    # test labels themselves
    clicks, negs = offer.logs_from_rows(tr, te if a.query_hist else None)
    hs = offer.histories_from_logs(clicks, negs, te.ev_user, te.ev_ts)
    S, Y = slates(te)
    ok = S >= 0
    one = np.flatnonzero(Y.sum(1) == 1)
    # one offer per test user, at the user's first test event; same candidates for every model
    _, fe = np.unique(te.ev_user, return_index=True)
    hs_u, t_u, users = [hs[e] for e in fe], te.ev_ts[fe], te.ev_user[fe]
    offer.set_model(models[libs[0]])
    cand = offer.candidates(hs_u, a.k)                      # candidates do not depend on the GBDT
    n_unfiltered = 0
    if cat is not None:                                     # only catalogue items valid at the user's time ...
        some = np.array([cat.valid(np.arange(cat.n), float(t)).any() for t in t_u])
        ok_c = cat.valid(np.where(cand < cat.n, cand, -1), t_u[:, None])
        cand = np.where(ok_c | ~some[:, None], cand, -1)    # ... unless NO item is valid then (e.g. round 1: the
        n_unfiltered = int((~some).sum())                   # catalogue opens with x_pred, after the feedback)
        if n_unfiltered:
            _log(f"{n_unfiltered:,} of {len(t_u):,} test users: no catalogue item valid at their time; offers unfiltered")
    later = {}
    c1 = te.clicked == 1
    for u, i, t in zip(te.ev_user[te.event[c1]], te.item[c1], te.ev_ts[te.event[c1]]):
        later.setdefault(int(u), []).append((int(i), int(t)))
    R = {name: evaluate(m, hs, S, Y, ok, one, hs_u, cand, t_u, cat, users, later) for name, m in models.items()}

    pop = np.bincount(tr.item[tr.clicked == 1], minlength=rows.n_items).astype(float)
    pop_s = np.where(ok, pop[np.where(ok, S, 0)] + 1e-9 * np.random.default_rng(a.seed).random(S.shape), -np.inf)
    top1_pop = (Y[one, np.argmax(pop_s[one], 1)] == 1).mean()

    final = "blend" if "blend" in R else libs[0]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "timestamp", "item_id", "p_click", "clicked_in_test"] + [f"item_{n}" for n in R])
        for k, (u, t) in enumerate(zip(users, t_u)):
            p = R[final]["pick"][k]
            w.writerow([ukeys[u], int(t), ikeys[p] if p >= 0 else "", f"{R[final]['p'][k]:.4f}",
                        int(R[final]["hit"][k])] + [ikeys[r["pick"][k]] if r["pick"][k] >= 0 else "" for r in R.values()])

    lines = [f"\n== {a.data} ({fmt}), train {len(tr.ev_ts):,} / test {len(te.ev_ts):,} events, "
             f"{len(one):,} one-click test slates, {len(fe):,} test users; fitted {ran}; test histories: "
             f"{'train + earlier test events (optimistic)' if a.query_hist else 'training period only (serving-like)'}",
             f"{'model':<8}{'AUC':>8}{'slateAUC':>10}{'top-1':>8}{'offer hit':>11}"]
    for n, r in R.items():
        lines.append(f"{n:<8}{r['auc']:>8.4f}{r['wauc']:>10.4f}{r['top1'].mean():>8.4f}{r['hit'].mean():>11.4f}")
    lines.append(f"{'popular':<8}{'':>8}{'':>10}{top1_pop:>8.4f}")
    if n_unfiltered:
        lines.append(f"note: {n_unfiltered:,} test users had no catalogue item valid at their time: offers unfiltered")
    base = "lgb" if "lgb" in R else libs[-1]
    for n in R:
        if n != base:
            lines.append(f"paired {n} - {base}: slateAUC {paired(R[n]['per'] - R[base]['per'])}, "
                         f"top-1 {paired(R[n]['top1'] - R[base]['top1'])}, "
                         f"offer hit {paired(R[n]['hit'] - R[base]['hit'])}")
    if len(libs) > 1:
        lines.append(f"same offer {libs[0]} vs {libs[1]}: {np.mean(R[libs[0]]['pick'] == R[libs[1]]['pick']):.3f} of users")
    if a.tune:
        lines.append("tuning (inner validation only, best first):")
        for v, k, c, trees, sec in tune_res[:5]:
            lines.append(f"  cfg {k:>2}{' (lane A default)' if k == 0 else ''}: val slateAUC {v:.4f}, {trees} trees, {c}")
        d0 = R["cat"]["per"] - R["lgb"]["per"]
        z0 = d0.mean() / (d0.std(ddof=1) / np.sqrt(len(d0)))
        m1 = fit_models(tr, cut, libs, a, params, seed=a.seed + 1)
        d1 = slate_auc(m1["cat"], tr, te) - slate_auc(m1["lgb"], tr, te)
        ok_ = z0 >= 2 and d1.mean() > 0
        lines.append(f"PRE-REGISTERED TEST: tuned cat - shipped lgb, test slateAUC seed {a.seed}: {paired(d0)}; "
                     f"seed {a.seed + 1}: {paired(d1)}  ->  {'PASS' if ok_ else 'FAIL (LightGBM stays)'}")
    if a.sanity:
        if fmt != "phase2":
            lines.append("sanity: skipped (the leak control rebuilds histories: Phase 2 format only)")
        else:
            lines += sanity(rows, cut, a)
    imp = gbdt.importance(models[libs[0]].gbdt, models[libs[0]].features, top=6)
    lines += [f"top features ({libs[0]}): " + ", ".join(f"{n} {g:.0f}" for n, g in imp),
              f"offers from '{final}' -> {a.out}   total {time.time() - t0:.0f}s"]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
