#!/usr/bin/env python3
"""Audience-view gate: paired single-offer chosen rate in marketplace v3 worlds with new items (in process, the same
market code as phase2/market/sweep.py: sim.market_step + rivals). Pre-register first, commit and push, then run.

    python phase2/offer/gate_audience.py --prereg                      # appends the pre-registrations to the ledger
    python phase2/offer/gate_audience.py --out DIR [--seeds 0,1,2,3,4,5] [--workers 2 --threads 2]
    python phase2/offer/gate_audience.py --out DIR --dev --seeds 9     # development seeds (never 0-5): no ledger

Per (world, seed) job, every arm faces the same world, round users, rivals and noise (common random numbers):
  A   lane A (OfferModel, extra=()) + the current new-item scorer (new_mode "base")             = current default
  B1  the same fitted model, new-item scorer in mode "aud" (audience view + exposure count)     (a)
  N1  as B1, but each new item's audience vector is swapped with another new item's (paired noise control of B1)
  B2  lane A refitted with the GBDT "aud" group (cos(taste, audience vector), log1p exposures) + mode "aud"  (a)+(b)
  N2  as B2, with the "aud" columns shuffled across GBDT training rows and the audience vectors swapped (control)
Every model is a 3-seed GBDT bag (lightgbm cpu). Each round: the share EXPLORE of users picked by a hash of
(seed, round, user) is offered a uniformly hashed new item (first_round 1..r), identically in every arm (release=own:
new items get exposures only from our own offers); every other user gets argmax p over lane A's 50 candidates, which
include k_new = 5 new items scored by the arm's new-item scorer once our released responses cover them. After each
round the arm calls observe() on ALL its released rows so far (our offers + accept / reject).
Metric per (world, seed, round, user): our expected credit p_item / owners (sum over users / n = exp_click_rate).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
MARKET = os.path.join(REPO, "phase2", "market")
sys.path[:0] = [MARKET]
from threadcap import cap_threads, early_threads  # noqa: E402

if __name__ == "__main__":
    cap_threads(early_threads("2"))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

sys.path[:0] = [REPO, HERE, os.path.join(MARKET, "agents")]

LEDGER = os.path.join(HERE, "gates", "ledger.jsonl")
RIVALS_ = ["popular", "recent", "coclick"]
WORLDS = {"nov": dict(new_items=20),
          "nov_drift": dict(new_items=20, new_boost=0.5, drift=0.2)}
SIZE = dict(users=2000, items=1000, n_req=1000, rounds=4)
EXPLORE, K, N_SEEDS = 0.10, 50, 3
ARMS = ["A", "B1", "N1", "B2", "N2"]
SELECT, CONFIRM = [0, 1, 2], [3, 4, 5]
NAMES = {"B1": "audience view: new-item scorer mode aud (B1) vs current default (A), market v3 chosen rate",
         "B2": "audience view: new-item scorer aud + GBDT aud group (B2) vs current default (A), market v3 chosen rate"}
RULE = ("Paired rows = (world, seed, round 1-4, user) over worlds nov (new_items 20/round) and nov_drift (new_items "
        "20, new_boost 0.5, drift 0.2), 2000 users / 1000 items / 1000 requests / 4 rounds, rivals popular, recent, "
        "coclick, release own, explore share 0.10 identical in every arm. Value = our expected credit p_item/owners. "
        "Delta = mean(arm) - mean(A). toolkit.valid.paired_bootstrap (metric = mean, groups = world|seed|user, "
        "1000 draws) on the SELECT seeds 0-2 and the CONFIRM seeds 3-5. noise = |full Delta(N - A)| over seeds 0-5 "
        "(N1 for B1, N2 for B2). PASS iff P(better) >= 0.85 on select AND on confirm AND full Delta >= 2 x noise. "
        "Default (new_mode 'base', extra=()) flips only on PASS; if both pass, B1 is preferred unless B2 - B1 is "
        "also >= 2 x noise. Secondary (not a decision): AUC of the aud vs base new-item logit on the explore offers "
        "of rounds 2-4 whose item has < 5 recorded plays, from arm A's state.")


class Mean:
    higher_is_better = True

    def __init__(self, y, pred):
        self.v = np.asarray(pred, float)

    def __call__(self, w=None):
        return float(self.v.mean() if w is None else (self.v * w).sum() / w.sum())


def fit_model(hist, n_items, extra=(), shuffle=()):
    import offer
    import lanea_lib as la
    m = offer.OfferModel(dim=12, seed=0, lib="lgb", device="cpu", n_seeds=N_SEEDS, extra=extra,
                         shuffle_groups=shuffle)
    return m.fit(la.rows_from_hist(hist, n_items, 0))


def swap_ax(m, n_known, seed, r):
    """Noise control: permute the audience vectors (and exposure counts) among the new items."""
    st = m.new.state
    if st is None:
        return
    ids = np.arange(n_known, st["n_all"])
    if len(ids) < 2:
        return
    p = np.random.default_rng([seed, r, 999]).permutation(ids)
    st["ax"] = st["ax"].copy(); st["nexp"] = st["nexp"].copy()
    st["ax"][ids], st["nexp"][ids] = st["ax"][p], st["nexp"][p]


def run_job(job):
    world, seed, a = job
    cap_threads(a["threads"])
    import sim
    import offer
    from rivals import Stats
    t0 = time.time()
    w0, hist = sim.World.generate(SIZE["users"], SIZE["items"], seed, v3=dict(WORLDS[world]))
    n0 = w0.n_items
    mA = fit_model(hist, n0)
    mB = fit_model(hist, n0, extra=("aud",))
    mN = fit_model(hist, n0, extra=("aud",), shuffle=("aud",))
    t_fit = time.time() - t0
    arm_model = {"A": (mA, "base", False), "B1": (mA, "aud", False), "N1": (mA, "aud", True),
                 "B2": (mB, "aud", False), "N2": (mN, "aud", True)}
    out, aucrows, cost = [], [], {}
    for arm in a["arms"]:
        m, mode, swap = arm_model[arm]
        w = copy.deepcopy(w0)
        stats = {}
        fb_us, fbs = [], {}
        for r in range(1, SIZE["rounds"] + 1):
            w.advance(r, seed)
            req = sim.make_requests(w, r, SIZE["n_req"], seed, sim.t_end_of(w) + (r - 1) * sim.DAY)
            users = np.array([q["user_id"] for q in req], np.int64)
            # state from our released rows so far (reset, then one observe of everything)
            m.new.mode = mode
            m.recent = (np.zeros(0, np.int64),) * 4
            m.new.state = None
            t1 = time.time()
            if fb_us:
                fb = pl.concat(fb_us)
                m.observe(fb["user_id"].to_numpy(), fb["item_id"].to_numpy(), fb["timestamp"].to_numpy(),
                          fb["response"].to_numpy().astype(np.int64))
                if swap:
                    swap_ax(m, n0, seed, r)
            t_obs = time.time() - t1
            offer.set_model(m)
            hs = [[(i, t, 1) for i, t in zip(q["history_item_ids"], q["history_timestamps"])] for q in req]
            t1 = time.time()
            cand = m.candidates(hs, K)
            p = m.score(hs, cand)
            pick = offer.policy(p, cand)
            t_srv = time.time() - t1
            cost.setdefault(arm, []).append((t_obs, t_srv, len(req)))
            fr = w.first_round
            pool = np.flatnonzero((fr >= 1) & (fr <= r))
            ex = sim.uniform(seed, r, users, np.zeros(len(users), np.int64), 4242) < EXPLORE
            j = np.minimum((sim.uniform(seed, r, users, np.ones(len(users), np.int64), 4243) * len(pool)).astype(int),
                           len(pool) - 1)
            pick = np.where(ex, pool[j], pick).astype(np.int64)
            if arm == "A" and m.new.state is not None and r >= 2:      # secondary AUC rows (scores before release)
                st = m.new.state
                rec = m.recent
                npl = np.bincount(rec[1][(rec[3] == 1)], minlength=st["n_all"])
                e = np.flatnonzero(ex & (pick < st["n_all"]))
                e = e[(fr[pick[e]] < r) & (npl[pick[e]] < 5) & m._covered(pick[e])]
                if len(e):
                    hs_e = [hs[i] for i in e]
                    c_e = pick[e][:, None]
                    m.new.mode = "base"; zb = m._new_logit(hs_e, c_e)[:, 0]
                    m.new.mode = "aud"; za = m._new_logit(hs_e, c_e)[:, 0]
                    m.new.mode = mode
                    aucrows.append(pl.DataFrame({"world": world, "seed": seed, "round": r, "user": users[e],
                                                 "item": pick[e], "nplay": npl[pick[e]], "z_base": zb, "z_aud": za}))
            if w.n_items not in stats:
                stats[w.n_items] = Stats(hist, w.n_items)
            empty = sim.empty_feedback(False, False)
            riv = sim.rival_offers(RIVALS_, stats[w.n_items], req,
                                   lambda rn: pl.concat(fbs[rn]) if fbs.get(rn) else empty, seed, r)
            offers = {"us": pick, **riv}
            meta = {k_: [(None, None, None)] * len(req) for k_ in offers}
            rows, log, released = sim.market_step(w, req, offers, meta, seed, r, "own")
            for k_, v in released.items():
                if k_ != "us":
                    fbs.setdefault(k_, []).append(v)
            fb_us.append(released["us"])
            us = log.filter(pl.col("agent") == "us").sort("user_id")
            val = np.where(us["item_id"].to_numpy() >= 0,
                           us["p_item"].to_numpy() / np.maximum(us["owners"].to_numpy(), 1), 0.0)
            assert abs(val.mean() - rows["us"]["exp_click_rate"]) < 2e-4, (val.mean(), rows["us"]["exp_click_rate"])
            isnew = fr[us["item_id"].to_numpy()] >= 1
            rel = released["us"].select("user_id", "response").unique("user_id")
            resp = us.select("user_id").join(rel, on="user_id", how="left")["response"].fill_null(0).to_numpy()
            out.append(pl.DataFrame({"world": world, "seed": seed, "arm": arm, "round": r,
                                     "user": us["user_id"].to_numpy(), "v": val, "explore": ex[np.argsort(users)],
                                     "new_offer": isnew, "resp": resp.astype(np.int8)}))
    print(f"[aud] {world} seed {seed}: fits {t_fit:.0f}s, total {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    c = {arm: dict(observe_s=float(np.mean([x[0] for x in v])), serve_s=float(np.mean([x[1] for x in v])),
                   n=int(v[0][2])) for arm, v in cost.items()}
    return pl.concat(out), (pl.concat(aucrows) if aucrows else None), c


def evaluate(rows, aucrows, ledger, dev=False):
    from toolkit import valid
    seeds = sorted(rows["seed"].unique().to_list())
    piv = rows.pivot(on="arm", index=["world", "seed", "round", "user"], values="v").sort(["world", "seed", "round",
                                                                                          "user"])
    g = (piv["world"] + "|" + piv["seed"].cast(pl.Utf8) + "|" + piv["user"].cast(pl.Utf8)).to_numpy()
    sd = piv["seed"].to_numpy()
    y = np.zeros(len(piv))
    L = []
    res = {}
    mean = {arm: float(piv[arm].mean()) for arm in ARMS if arm in piv.columns}
    L.append("arm means (exp. chosen rate, rounds 1-4, all worlds / seeds): "
             + ", ".join(f"{k} {v:.4f}" for k, v in mean.items()))
    for arm in ("B1", "B2"):
        if arm not in piv.columns:
            continue
        ctrl = "N1" if arm == "B1" else "N2"
        def boot(seeds_, bs):
            mk = np.isin(sd, seeds_)
            if not mk.any():                                     # dev runs: a half without seeds
                return dict(delta=float("nan"), se=float("nan"), p_better=float("nan"))
            return valid.paired_bootstrap(y, piv["A"].to_numpy(), piv[arm].to_numpy(), g, Mean, 1000, bs, mask=mk)
        sel, con = boot(SELECT, 0), boot(CONFIRM, 1)
        full = valid.paired_bootstrap(y, piv["A"].to_numpy(), piv[arm].to_numpy(), g, Mean, 1000, 2)
        nz = abs(float(piv[ctrl].mean() - piv["A"].mean())) if ctrl in piv.columns else float("nan")
        ok = sel["p_better"] >= 0.85 and con["p_better"] >= 0.85 and full["delta"] >= 2 * nz
        verdict = "PASS" if ok else "FAIL"
        summary = (f"{NAMES[arm]}: select Δ={sel['delta']:+.5f} (SE {sel['se']:.5f}) P={sel['p_better']:.2f}; "
                   f"confirm Δ={con['delta']:+.5f} (SE {con['se']:.5f}) P={con['p_better']:.2f}; full Δ="
                   f"{full['delta']:+.5f}; noise |{ctrl}-A|={nz:.5f} -> {verdict}")
        res[arm] = dict(select=sel, confirm=con, full=full, noise=nz, verdict=verdict)
        L.append(summary)
        if not dev:
            reg, n_after = valid._registered(ledger, NAMES[arm])
            assert reg is not None and n_after == 0, "pre-register (commit, push) first; one result per prereg"
            with open(ledger, "a") as f:
                f.write(json.dumps({"type": "result", "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": NAMES[arm],
                                    "verdict": verdict, "summary": summary, "rerun": False}) + "\n")
    if "B1" in piv.columns and "B2" in piv.columns:
        d = valid.paired_bootstrap(y, piv["B1"].to_numpy(), piv["B2"].to_numpy(), g, Mean, 1000, 3)
        L.append(f"B2 - B1 (full): Δ={d['delta']:+.5f} P={d['p_better']:.2f}")
    # per world / round deltas and the share of new offers
    for wn in sorted(rows["world"].unique().to_list()):
        for arm in [x for x in ("B1", "N1", "B2", "N2") if x in piv.columns]:
            dd = piv.filter(pl.col("world") == wn).with_columns(d=pl.col(arm) - pl.col("A"))
            per_r = dd.group_by("round").agg(pl.col("d").mean()).sort("round")["d"].to_list()
            per_s = dd.group_by("seed").agg(pl.col("d").mean()).sort("seed")["d"].to_list()
            L.append(f"  {wn} {arm}-A per round {' '.join(f'{x:+.4f}' for x in per_r)}; per seed "
                     f"{' '.join(f'{x:+.4f}' for x in per_s)}")
    nshare = rows.filter(~pl.col("explore")).group_by("arm").agg(pl.col("new_offer").mean()).sort("arm")
    L.append("share of NON-explore offers that are new items: "
             + ", ".join(f"{a_} {v:.4f}" for a_, v in nshare.iter_rows()))
    if aucrows is not None and aucrows.height:
        from toolkit.valid import AUC
        lab = rows.filter(pl.col("arm") == "A").select("world", "seed", "round", "user", "resp")
        j = aucrows.join(lab, on=["world", "seed", "round", "user"], how="left")
        yv = j["resp"].to_numpy()
        ab, aa = AUC(yv, j["z_base"].to_numpy())(), AUC(yv, j["z_aud"].to_numpy())()
        gg = (j["world"] + "|" + j["seed"].cast(pl.Utf8) + "|" + j["user"].cast(pl.Utf8)).to_numpy()
        bt = valid.paired_bootstrap(yv, j["z_base"].to_numpy(), j["z_aud"].to_numpy(), gg, "auc", 1000, 4)
        L.append(f"secondary: AUC on explore offers of new items with < 5 recorded plays (rounds 2-4, arm A state, "
                 f"realised response): n = {j.height} rows, {int(yv.sum())} positives; current scorer {ab:.4f}, "
                 f"audience mode {aa:.4f}; Δ {aa - ab:+.4f} (SE {bt['se']:.4f}, P {bt['p_better']:.2f})")
        res["auc"] = dict(n=j.height, pos=int(yv.sum()), base=ab, aud=aa, se=bt["se"], p=bt["p_better"])
    return L, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--prereg", action="store_true")
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--seeds", default="0,1,2,3,4,5")
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ledger", default=LEDGER)
    a = ap.parse_args()
    from toolkit import valid
    if a.prereg:
        settings = dict(worlds=WORLDS, size=SIZE, explore=EXPLORE, k=K, n_seeds=N_SEEDS, rivals=RIVALS_,
                        release="own", aud_lam=5.0, select=SELECT, confirm=CONFIRM, lib="lgb", device="cpu",
                        dev_seeds="9 (world nov) only, before this pre-registration")
        for arm in ("B1", "B2"):
            valid.preregister(a.ledger, NAMES[arm], settings, metric="market_chosen_rate_paired", rule=RULE)
            print("pre-registered:", NAMES[arm])
        return
    seeds = [int(s) for s in a.seeds.split(",")]
    if not a.dev:
        assert seeds == SELECT + CONFIRM, "the gate runs seeds 0-5 exactly once; use --dev for anything else"
        assert all(n == 0 for n in (valid._registered(a.ledger, NAMES[x])[1] for x in ("B1", "B2")))
        assert all(valid._registered(a.ledger, NAMES[x])[0] for x in ("B1", "B2")), "pre-register first"
    else:
        assert not set(seeds) & set(SELECT + CONFIRM), "dev mode: seeds 0-5 are reserved for the gate"
    os.makedirs(a.out, exist_ok=True)
    jobs = [(wn, s, dict(threads=a.threads, arms=a.arms.split(","))) for wn in a.worlds.split(",") for s in seeds]
    R, AU, C = [], [], []
    with ProcessPoolExecutor(a.workers) as ex:
        for rows, au, c in ex.map(run_job, jobs):
            R.append(rows); C.append(c)
            if au is not None:
                AU.append(au)
    rows = pl.concat(R)
    rows.write_parquet(os.path.join(a.out, "rows.parquet"))
    au = pl.concat(AU) if AU else None
    if au is not None:
        au.write_parquet(os.path.join(a.out, "auc_rows.parquet"))
    L, res = evaluate(rows, au, a.ledger, a.dev)
    cost = {arm: dict(observe_s=float(np.mean([c[arm]["observe_s"] for c in C if arm in c])),
                      serve_s=float(np.mean([c[arm]["serve_s"] for c in C if arm in c]))) for arm in a.arms.split(",")}
    L.append("cost per round (1000 requests, mean): " + "; ".join(
        f"{k_} observe {v['observe_s'] * 1000:.0f} ms, candidates+score+policy {v['serve_s'] * 1000:.0f} ms"
        for k_, v in cost.items()))
    print("\n".join(L))
    with open(os.path.join(a.out, "GATE.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
