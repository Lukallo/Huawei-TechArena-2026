"""Checks for the rival bots and the arena. Needs only numpy + pandas (no LightGBM).

    python make_synth.py --out synth
    python agents/test_agents.py synth
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from arena import load_world, market_shares  # noqa: E402
from rivals import RIVALS, PopularBot, RandomBot  # noqa: E402


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "synth"
    train, users, truth = load_world(folder)
    U, V, C, beta, gamma = truth
    catalogue = set(train["all_items"])
    bots = [cls() for cls in RIVALS]
    for b in bots:
        b.fit(train)

    # test 1: every bot gives one real catalogue item for every user, including users with no history
    for b in bots:
        for _, hist in users[:500] + [("nobody", [])]:
            item = b.offer(hist)
            assert item in catalogue, f"{b.name} offered an item that doesn't exist: {item}"
    print("ok  every bot offers a real item, also for empty histories")

    # test 2: same seed, same answers (so results can be repeated)
    r1, r2 = RandomBot(seed=1), RandomBot(seed=1)
    r1.fit(train)
    r2.fit(train)
    assert [r1.offer([]) for _ in range(50)] == [r2.offer([]) for _ in range(50)]
    print("ok  random bot is repeatable with a fixed seed")

    # test 3: popular bot skips items the user already clicked
    p = PopularBot()
    p.fit(train)
    top = p.ranking[0]
    assert p.offer([top]) != top
    print("ok  popular bot skips items already in the user's history")

    # test 4: shares are real probabilities: each between 0 and 1, and bots + 'nothing' add up to 100%
    offers = list(zip(*[[b.offer(h) for _, h in users] for b in bots]))
    share, none = market_shares(offers, users, truth)
    assert np.all(share >= 0) and np.all(share <= 1) and 0 <= none <= 1
    assert abs(share.sum() + none - 1) < 1e-9, share.sum() + none
    print(f"ok  shares add up to 100% ({share.sum():.3f} + {none:.3f})")

    # test 5: two bots offering the same item split it fairly (50/50)
    same = [(o[0], o[0]) for o in offers]
    s, _ = market_shares(same, users, truth)
    assert abs(s[0] - s[1]) < 1e-12
    print("ok  identical offers are split 50/50")

    # test 6: a cheating bot that knows each user's hidden taste must beat every rival. If it didn't,
    # the arena's choice rule would be wrong
    items = list(V)
    M = np.stack([V[i] for i in items])
    cheat = [items[int(np.argmax(M @ U[u]))] for u, _ in users]
    for k, b in enumerate(bots):
        s, _ = market_shares(list(zip(cheat, [o[k] for o in offers])), users, truth)
        assert s[0] > s[1], f"cheater lost to {b.name}"
    s, _ = market_shares(list(zip(cheat, [o[2] for o in offers])), users, truth)
    print(f"ok  a bot that knows the hidden tastes beats every rival (vs taste: {s[0]:.1%} v {s[1]:.1%})")

    print("\nall checks passed")


if __name__ == "__main__":
    main()
