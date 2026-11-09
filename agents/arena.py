"""Mini practice marketplace for the rival bots (a first, simple version of PHASE2_PREP.md job #3).

ASSUMPTION (Phase 2 rules not out yet): each agent offers ONE item to a user, the user sees all the offers
together and picks one of them or nothing, using the same choice rule as Phase 1's simulator:
    utility(item) = beta * (user taste . item taste) + gamma * [item in user's last 20 clicks]
    P(pick item)  = exp(utility) / (exp(no_click_level) + sum of exp(utility) over the offers)
We use the exact probabilities instead of rolling dice, so results don't jump around between runs.

Runs on the fake world from make_synth.py (which saves the hidden tastes in truth.npz):
    python make_synth.py --out synth
    python agents/arena.py synth
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from rivals import RIVALS  # noqa: E402


def load_world(folder):
    # read the training clicks: only the columns we need, only rows where something was clicked
    tr = pd.read_csv(os.path.join(folder, "train.csv"), usecols=["user_id", "item_id", "clicked"])
    clicks = tr[tr.clicked == 1]
    train = {
        "clicked_users": clicks.user_id.tolist(),
        "clicked_items": clicks.item_id.tolist(),
        "all_items": tr.item_id.unique(),
    }
    # read the evaluation file: one event per user; keep each user's click history
    ev = pd.read_csv(os.path.join(folder, "evaluation.csv"), usecols=["user_id", "history_item_ids"])
    ev = ev.drop_duplicates("user_id")
    users = [(u, json.loads(h)) for u, h in zip(ev.user_id, ev.history_item_ids)]
    # read the hidden truth (only the arena may look at this, never a bot)
    t = np.load(os.path.join(folder, "truth.npz"))
    beta, gamma = float(t["params"][0]), float(t["params"][1])
    U = dict(zip(t["user_id"], t["U"]))
    V = dict(zip(t["item_id"], t["V"]))
    C = dict(zip(t["user_id"], t["cu"]))
    return train, users, (U, V, C, beta, gamma)


def market_shares(offers_per_user, users, truth):
    """offers_per_user[i] = one item per agent for user i. Returns each agent's expected share, and the share choosing nothing."""
    U, V, C, beta, gamma = truth
    n_agents = len(offers_per_user[0])
    wins = np.zeros(n_agents)
    nothing = 0.0
    for (user, hist), offers in zip(users, offers_per_user):
        recent = set(hist[-20:])
        # the user only sees each distinct item once
        distinct = list(dict.fromkeys(offers))
        util = np.array([beta * U[user] @ V[it] + gamma * (it in recent) for it in distinct])
        top = max(util.max(), C[user])
        e = np.exp(util - top)
        e_none = np.exp(C[user] - top)
        p = dict(zip(distinct, e / (e.sum() + e_none)))
        # each agent gets its item's probability, split between all agents that offered that item
        for k, it in enumerate(offers):
            wins[k] += p[it] / offers.count(it)
        nothing += e_none / (e.sum() + e_none)
    return wins / len(users), nothing / len(users)


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "synth"
    train, users, truth = load_world(folder)
    bots = [cls() for cls in RIVALS]
    for b in bots:
        b.fit(train)
    # every bot makes its offer to every evaluation user (done once, reused for every match-up)
    offers = {b.name: [b.offer(h) for _, h in users] for b in bots}

    print(f"{len(users):,} users, {len(train['all_items']):,} items\n")
    print("1) Everyone in one market (share of users won, expected)")
    names = [b.name for b in bots]
    share, none = market_shares(list(zip(*[offers[n] for n in names])), users, truth)
    for n, s in sorted(zip(names, share), key=lambda x: -x[1]):
        print(f"   {n:8s} {s:6.1%}")
    print(f"   {'nothing':8s} {none:6.1%}\n")

    print("2) One-on-one: row bot's share vs column bot's share")
    print("   " + " " * 9 + "".join(f"{n:>16s}" for n in names))
    for a in names:
        row = []
        for b in names:
            if a == b:
                row.append(f"{'-':>16s}")
                continue
            s, _ = market_shares(list(zip(offers[a], offers[b])), users, truth)
            row.append(f"{s[0]:7.1%} v {s[1]:5.1%}")
        print(f"   {a:8s} " + "".join(f"{x:>16s}" for x in row))


if __name__ == "__main__":
    main()
