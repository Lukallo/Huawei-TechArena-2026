#!/usr/bin/env python3
"""Taste A/B gate (I1 / I4 / I5 + combination): paired, seed-bagged single-offer chosen rate, select / confirm halves.

Ideas (each an OfferModel switch, default OFF; ideas credited to team ATU's public Phase 1 write-up, our own code):
  I1  taste="all"       user taste = mean vector of EVERY known click (up to offer.LONG), not only the last 20
  I4  vec_seeds=3       bootstrap-bagged, Procrustes-aligned item vectors (offer.item_vectors_bag)
  I5  extra=("repeat",) whole-history repeat count / clicks-ago / hours-since / share (delta over the base's in_hist
                        and clicks_ago, which already cover the last 20 clicks for every user)
  combo                 every idea with D > 0 in this run (decided by the pre-registered rule, below); if fewer than
                        two have D > 0: all three.

    python phase2/offer/gate_taste.py --prereg --ledger L --tag synth7                       # FIRST; commit + push
    python phase2/offer/gate_taste.py --data DIR --ledger L --tag synth7 [--out res.json]    # then run once

Fits: every arm is fitted once per seed s (OfferModel(seed=s, n_seeds=1): the GBDT seed AND the I4 bootstrap seed
move with s); select half = seeds --sel, confirm half = seeds --conf (a seed bag of len(sel) / len(conf) fits per half).
The held-out users (each user's first event after the cutoff) are served through candidates / score / policy (k 50,
objective None) and the offer's expected chosen probability is computed with the world's MNL (truth.npz, used ONLY
for that):  chosen = sigmoid(beta u.v_j + gamma 1[j in the last 20 clicks] - c_u).
Control: I1 and I4 add no column, so their control is the base. I5 (and any combination containing it) adds
columns, so its control is the base + the same columns PERMUTED across training rows (shuffle_groups; the
uninformative-column refit control): the decision is idea minus that control, never idea minus the base.
d_{h,s} = per-user chosen(idea, s) - chosen(control, s) (paired on seed s and users).
D_h = mean over the half's seeds and users;  P_h = P(D_h > 0) under a TWO-LEVEL bootstrap (2,000 draws): seeds of
the half resampled with replacement AND Poisson user weights, so between-fit variance is counted.
D = (D_sel + D_conf) / 2;  noise = |chosen(base, sel seeds) - chosen(base, conf seeds)| (A-vs-A refit noise between
two disjoint seed bags of the unchanged arm, same users).  PASS iff P_sel >= 0.85 AND P_conf >= 0.85 AND D >= 2 x noise.
Secondary (no rule): held-out slate AUC on the labels of evaluation.csv (real labels on adapter worlds).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402
from gate_features import eval_set  # noqa: E402
from toolkit import valid  # noqa: E402

IDEAS = {"I1": dict(taste="all"), "I4": dict(vec_seeds=3), "I5": dict(extra=("repeat",))}
NAME = "taste-ab {idea} paired chosen rate [{tag}]"
RULE = ("PASS iff P_sel >= 0.85 AND P_conf >= 0.85 AND D >= 2 x noise. One fit per seed (GBDT seed and I4 "
        "bootstrap seed = s); select seeds {sel}, confirm seeds {conf}. D_h = mean over the half's seeds and held-out "
        "users of chosen(idea, s) - chosen(control, s); control = base for I1 / I4, base + the idea's columns "
        "permuted across training rows for I5 and any combination containing I5. chosen = world-MNL expected "
        "chosen probability of the single offer (truth.npz). P_h = P(D_h > 0) by a 2,000-draw two-level bootstrap "
        "(seeds with replacement x Poisson users). D = mean of the two halves, noise = |chosen(base, sel) - "
        "chosen(base, conf)| (A-vs-A refit noise). Base = lane A defaults "
        "(extra=(), taste last20, vec_seeds 1), lib {lib} cpu, k 50, objective None. AUC secondary, no rule. "
        "combo = every idea with D > 0 in the same run; if fewer than two: I1+I4+I5. "
        "Ship (flip the default) only if the gate PASSes on synth7 (local) AND on at least 2 of the 3 muthur "
        "real-data worlds (kuairand, movielens, yambda; phase2/offer/RUN_TASTE_ON_MUTHUR.md) AND no real world "
        "has D < -2 x noise.")


def combine(names):
    cfg = {}
    for nm in names:
        for k, v in IDEAS[nm].items():
            cfg[k] = tuple(cfg.get(k, ())) + tuple(v) if k == "extra" else v
    return cfg


def boot_p(d, n_boot=2000, seed=0):
    """d (n_fits, n_users) paired differences. Two-level bootstrap: fits with replacement x Poisson user weights."""
    rng = np.random.default_rng(seed)
    d = np.atleast_2d(d)
    nf, nu = d.shape
    w = rng.poisson(1.0, (n_boot, nu)).astype(np.float64)
    per = (w @ d.T) / np.maximum(w.sum(1), 1)[:, None]                 # (n_boot, n_fits)
    j = rng.integers(0, nf, (n_boot, nf))
    m = np.take_along_axis(per, j, 1).mean(1)
    return float((m > 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prereg", action="store_true")
    ap.add_argument("--ideas", default="I1,I4,I5,combo")
    ap.add_argument("--sel", default="0,1,2")
    ap.add_argument("--conf", default="3,4,5")
    ap.add_argument("--lib", default="lgb")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out")
    a = ap.parse_args()
    sel = [int(x) for x in a.sel.split(",")]
    conf = [int(x) for x in a.conf.split(",")]
    assert sel == list(range(sel[0], sel[0] + len(sel))) and conf == list(range(conf[0], conf[0] + len(conf)))
    assert not set(sel) & set(conf), "select and confirm seeds must be disjoint"
    ideas = [x for x in a.ideas.split(",") if x]
    rule = RULE.format(sel=a.sel, conf=a.conf, lib=a.lib)
    if a.prereg:
        for idea in ideas:
            valid.preregister(a.ledger, NAME.format(idea=idea, tag=a.tag),
                              settings={"idea": idea, "cfg": {k: list(v) if isinstance(v, tuple) else v
                                                              for k, v in IDEAS.get(idea, {}).items()},
                                        "sel": sel, "conf": conf, "lib": a.lib, "device": "cpu", "k": a.k,
                                        "tag": a.tag},
                              metric="solo_chosen_rate_paired", rule=rule)
        print(f"pre-registered {ideas} for {a.tag}")
        return
    for idea in ideas:
        reg, n_after = valid._registered(a.ledger, NAME.format(idea=idea, tag=a.tag))
        assert reg is not None and n_after == 0, f"{idea}: pre-register (and commit) first; one result per prereg"
        assert reg["settings"]["sel"] == sel and reg["settings"]["conf"] == conf, f"{idea}: seeds differ from prereg"
    t0 = time.time()
    D = a.data
    L, tr, te, cut, hs, slate, y = eval_set(D)
    T = np.load(f"{D}/truth.npz")
    beta, gamma = float(T["params"][0]), float(T["params"][1])
    uidx = {s: k for k, s in enumerate(T["user_id"])}
    iidx = {s: k for k, s in enumerate(T["item_id"])}
    Ut = T["U"][[uidx[s] for s in L.user_ids[te.ev_user]]]
    cu = T["cu"][[uidx[s] for s in L.user_ids[te.ev_user]]]
    Vt = T["V"][[iidx[s] for s in L.item_ids]]
    H = offer.HistBatch.from_histories(hs).H
    yl = y.ravel()
    lab = yl >= 0
    users = np.repeat(te.ev_user, slate.shape[1])
    nclk = np.array([sum(e[2] in (1, 2) for e in h) for h in hs])
    print(f"[{a.tag}] data {time.time() - t0:.0f}s: {len(hs):,} held-out users, {tr.n_items:,} items, known clicks "
          f"per user median {np.median(nclk):.0f} / mean {nclk.mean():.1f} / share > 20: {np.mean(nclk > 20):.2f}",
          flush=True)

    def chosen(items):
        z = beta * np.einsum("nd,nd->n", Ut, Vt[items]) + gamma * (H == items[:, None]).any(1)
        return 1 / (1 + np.exp(cu - z))

    cache = {}

    def run(key, cfg):
        if key in cache:
            return cache[key]
        out = {}
        for half, seeds in (("sel", sel), ("conf", conf)):
            ch, aucs, picks = [], [], []
            for sd in seeds:
                t = time.time()
                m = offer.OfferModel(lib=a.lib, device="cpu", new_items=False, seed=sd, n_seeds=1,
                                     **cfg).fit(tr, t_end=cut)
                offer.set_model(m)
                cand = offer.candidates(hs, a.k)
                pick = offer.policy(offer.score(hs, cand), cand)
                ps = m.score(hs, slate).ravel()
                aucs.append(valid.AUC(yl[lab], ps[lab])() if 0 < yl[lab].sum() < lab.sum() else float("nan"))
                ch.append(chosen(pick)); picks.append(pick)
                print(f"  {key:10s} {half:4s} seed {sd}: chosen {ch[-1].mean():.4f}, AUC {aucs[-1]:.4f}, "
                      f"trees {m.gbdt[2]} ({time.time() - t:.0f}s)", flush=True)
            out[half] = dict(ch=np.array(ch), auc=float(np.mean(aucs)), pick=picks)
        cache[key] = out
        return out

    base = run("base", {})
    noise = abs(base["sel"]["ch"].mean() - base["conf"]["ch"].mean())
    print(f"  base A-vs-A noise {noise:.4f} (seed {sel[0]} vs {conf[0]}: picks differ for "
          f"{np.mean(base['sel']['pick'][0] != base['conf']['pick'][0]):.3f} of users)", flush=True)
    res = {"tag": a.tag, "noise": noise, "base": {h: {"chosen": float(base[h]["ch"].mean()), "auc": base[h]["auc"]}
                                                   for h in ("sel", "conf")}}
    for idea in ideas:
        if idea == "combo":
            pos = [i for i in ("I1", "I4", "I5") if i in res and res[i]["D"] > 0]
            members = pos if len(pos) >= 2 else ["I1", "I4", "I5"]
        else:
            members = [idea]
        cfg = combine(members)
        arm = run("+".join(members), cfg)
        if "extra" in cfg:          # added columns: control = base + the same columns permuted across training rows
            ctl_key = "shuf:" + "+".join(cfg["extra"])
            ctl = run(ctl_key, dict(extra=cfg["extra"], shuffle_groups=cfg["extra"]))
        else:
            ctl_key, ctl = "base", base
        dh = {h: arm[h]["ch"] - ctl[h]["ch"] for h in ("sel", "conf")}            # (seeds, users)
        Dh = {h: float(dh[h].mean()) for h in dh}
        P = {h: boot_p(dh[h], seed=11 if h == "sel" else 12) for h in dh}
        Dm = (Dh["sel"] + Dh["conf"]) / 2
        se_u = float(np.sqrt(sum(dh[h].mean(0).var(ddof=1) / dh[h].shape[1] for h in dh)) / 2)
        sd_fit = float(np.std(np.r_[dh["sel"].mean(1), dh["conf"].mean(1)], ddof=1))
        verdict = "PASS" if (P["sel"] >= 0.85 and P["conf"] >= 0.85 and Dm >= 2 * noise) else "FAIL"
        dauc = np.mean([arm[h]["auc"] - ctl[h]["auc"] for h in ("sel", "conf")])
        d_base = np.mean([(arm[h]["ch"] - base[h]["ch"]).mean() for h in ("sel", "conf")])
        name = NAME.format(idea=idea, tag=a.tag)
        summary = (f"{name} ({'+'.join(members)}): D = {Dm:+.4f} (sel {Dh['sel']:+.4f} P {P['sel']:.2f} / conf "
                   f"{Dh['conf']:+.4f} P {P['conf']:.2f}) vs control {ctl_key}, noise {noise:.4f}, SE_users "
                   f"{se_u:.4f}, SD per-fit D {sd_fit:.4f}, dAUC {dauc:+.4f}; vs base (info) {d_base:+.4f} -> {verdict}")
        print(summary, flush=True)
        with open(a.ledger, "a") as f:
            f.write(json.dumps({"type": "result", "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name,
                                "verdict": verdict, "summary": summary, "rerun": False}) + "\n")
        res[idea] = {"members": members, "control": ctl_key, "D_vs_base": float(d_base), "sd_fit": sd_fit, "D": Dm, "D_sel": Dh["sel"], "D_conf": Dh["conf"], "P_sel": P["sel"],
                     "P_conf": P["conf"], "noise": noise, "se_users": se_u, "dAUC": float(dauc), "verdict": verdict,
                     "chosen": {h: float(arm[h]["ch"].mean()) for h in ("sel", "conf")},
                     "chosen_per_fit": {h: arm[h]["ch"].mean(1).tolist() for h in ("sel", "conf")},
                     "auc": {h: arm[h]["auc"] for h in ("sel", "conf")}}
    print(f"[{a.tag}] total {time.time() - t0:.0f}s")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
