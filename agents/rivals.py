"""Rival agents for the Phase 2 practice marketplace (PHASE2_PREP.md job #6).

Each bot answers one question: "for this user, which item do I offer?"
They are sparring partners, not our real agent. Every bot has the same shape:

    bot.fit(train)          # learn whatever it needs from past clicks
    bot.offer(history)      # history = list of item ids the user clicked before -> one item id

`train` is a dict built by arena.load_world(): lists of shown slates and which item (if any) was clicked.
"""
from collections import Counter, defaultdict

import numpy as np


class RandomBot:
    """Offers a random item from the catalogue. If our agent can't beat this, something is broken."""

    name = "random"

    def __init__(self, seed=0):
        # make a random-number generator with a fixed seed, so every run gives the same answers
        self.rng = np.random.default_rng(seed)

    def fit(self, train):
        # remember the full list of items it is allowed to pick from
        self.items = train["all_items"]

    def offer(self, history):
        # ignore the user completely and pick any item at random
        return self.items[self.rng.integers(len(self.items))]


class PopularBot:
    """Always offers the item that was clicked most in training. What a lazy team builds."""

    name = "popular"

    def fit(self, train):
        # count how many times each item was clicked
        counts = Counter(train["clicked_items"])
        # keep the items in order from most clicked to least clicked
        self.ranking = [item for item, _ in counts.most_common()]

    def offer(self, history):
        # offer the number-one item, unless the user has already clicked it a lot (then try the next one)
        for item in self.ranking:
            if item not in history:
                return item
        return self.ranking[0]


class TasteBot:
    """'People who clicked what you clicked also clicked...' What a sensible team builds.

    Learns which items tend to be clicked by the same users (co-clicks), then offers the item
    most linked to this user's history. Falls back to the popular item for users with no history.
    """

    name = "taste"

    def fit(self, train):
        # step 1: for every user, collect the set of items they clicked
        user_items = defaultdict(set)
        for user, item in zip(train["clicked_users"], train["clicked_items"]):
            user_items[user].add(item)
        # step 2: for every pair of items clicked by the same user, add 1 to their link score
        self.links = defaultdict(Counter)
        for items in user_items.values():
            items = list(items)
            for a in items:
                for b in items:
                    if a != b:
                        self.links[a][b] += 1
        # step 3: also keep a popularity list, for users with an empty history
        self.fallback = PopularBot()
        self.fallback.fit(train)

    def offer(self, history):
        # if we know nothing about the user, behave like the popular bot
        if not history:
            return self.fallback.offer(history)
        # add up the link scores from every item in the user's history
        score = Counter()
        for h in history:
            score.update(self.links.get(h, {}))
        # don't offer something they already clicked (that is a different strategy: FavouritesBot)
        for h in set(history):
            score.pop(h, None)
        # offer the best-linked item, or fall back to popular if nothing is linked
        if score:
            return score.most_common(1)[0][0]
        return self.fallback.offer(history)


RIVALS = [RandomBot, PopularBot, TasteBot]
