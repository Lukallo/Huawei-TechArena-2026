#!/usr/bin/env python3
"""Decision-metric gate: paired listener-simulated solo chosen rate of two feature sets, seed-bagged.

    python phase2/offer/gate_policy.py --prereg --ledger phase2/offer/gates/ledger.jsonl --tag seed0    # FIRST; commit
    python phase2/offer/gate_policy.py --data DIR --ledger phase2/offer/gates/ledger.jsonl --tag seed0

Per arm (A = extra=(), the v1 features; B = extra=whole,skip) one OfferModel is fitted with n_seeds = 3 (GBDT seeds
0, 1, 2 on identical rows and state). The arm is evaluated (a) as the seed bag (raw margins averaged: what ships) and
(b) member by member. Held-out users of the evaluation events are served through candidates / score / policy (k 50,
objective None) and the offer's expected chosen probability is computed with the generator's MNL (truth.npz is used
ONLY for that). Statistic: D = mean over users of chosen(B_bag) - chosen(A_bag).
SE_total = sqrt(SE_users^2 + Var_j(d_j) / 3), d_j = mean chosen(B_member_j) - chosen(A_member_j) (between-fit variance).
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

NAME = "scorer-v2 policy gate whole+skip, seed-bagged chosen rate [{tag}]"
RULE = ("FLIP the default to extra=(whole, skip) iff on BOTH data seeds 0 and 1: D > 2 x SE_total, where D = paired "
        "mean over held-out users of chosen(B_bag) - chosen(A_bag), A = extra=(), B = extra=(whole, skip), each a "
        "3-seed GBDT bag (seeds 0-2, margins averaged, lib lgb cpu, other settings default), SE_total = "
        "sqrt(SE_users^2 + Var_j(d_j)/3) with d_j the paired member-j difference. Otherwise keep extra=().")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--prereg", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    name = NAME.format(tag=a.tag)
    if a.prereg:
        valid.preregister(a.ledger, name, settings={"A": [], "B": ["whole", "skip"], "n_seeds": a.n_seeds,
                                                    "lib": "lgb", "device": "cpu", "k": 50, "tag": a.tag},
                          metric="solo_chosen_rate_paired", rule=RULE)
        print(f"pre-registered: {name}")
        return
    reg, n_after = valid._registered(a.ledger, name)
    assert reg is not None and n_after == 0, "pre-register (and commit) first; one result per pre-registration"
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

    def chosen(items):
        z = beta * np.einsum("nd,nd->n", Ut, Vt[items]) + gamma * (H == items[:, None]).any(1)
        return 1 / (1 + np.exp(cu - z))

    res = {}
    for arm, ex in (("A", ()), ("B", ("whole", "skip"))):
        t = time.time()
        m = offer.OfferModel(lib="lgb", device="cpu", extra=ex, n_seeds=a.n_seeds, new_items=False).fit(tr, t_end=cut)
        offer.set_model(m)
        cand = offer.candidates(hs, 50)
        full = list(m.gbdt_bag)
        picks = {}
        for j, mem in enumerate(full):
            m.gbdt_bag = [mem]
            picks[j] = offer.policy(offer.score(hs, cand), cand)
        m.gbdt_bag = full
        picks["bag"] = offer.policy(offer.score(hs, cand), cand)
        res[arm] = {j: chosen(p) for j, p in picks.items()}
        res[arm]["_picks"] = picks
        mem_rates = [res[arm][j].mean() for j in range(a.n_seeds)]
        chg = [np.mean(picks[i] != picks[j]) for i in range(a.n_seeds) for j in range(i + 1, a.n_seeds)]
        print(f"{arm} extra={ex or '()'}: bag chosen {res[arm]['bag'].mean():.4f}; members "
              f"{' '.join(f'{r:.4f}' for r in mem_rates)} (spread {np.std(mem_rates, ddof=1):.4f}); "
              f"pick change between member refits {min(chg):.3f}-{max(chg):.3f}; bag vs member0 "
              f"{np.mean(picks['bag'] != picks[0]):.3f} ({time.time() - t:.0f}s)", flush=True)
    d = res["B"]["bag"] - res["A"]["bag"]
    se_u = d.std(ddof=1) / np.sqrt(len(d))
    dj = np.array([(res["B"][j] - res["A"][j]).mean() for j in range(a.n_seeds)])
    se_t = float(np.sqrt(se_u ** 2 + dj.var(ddof=1) / a.n_seeds))
    verdict = "PASS" if d.mean() > 2 * se_t else "FAIL"
    summary = (f"{name}: D = {d.mean():+.4f}, SE_users {se_u:.4f}, member diffs {np.round(dj, 4).tolist()}, "
               f"SE_total {se_t:.4f}, z {d.mean() / se_t:+.2f} -> {verdict}")
    print(summary)
    with open(a.ledger, "a") as f:
        f.write(json.dumps({"type": "result", "t": time.strftime("%Y-%m-%dT%H:%M:%S"), "name": name, "verdict": verdict,
                            "summary": summary, "rerun": False}) + "\n")
    if a.out:
        json.dump({"D": float(d.mean()), "se_users": float(se_u), "member_diffs": dj.tolist(), "se_total": se_t,
                   "verdict": verdict,
                   "A": {str(k): float(v.mean()) for k, v in res["A"].items() if k != "_picks"},
                   "B": {str(k): float(v.mean()) for k, v in res["B"].items() if k != "_picks"}},
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
