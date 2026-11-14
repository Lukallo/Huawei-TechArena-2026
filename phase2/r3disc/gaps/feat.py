"""History features. hist(FB) -> per-user structures and global item stats."""
import collections, numpy as np
from load import *

class Hist:
    def __init__(self, events):
        # events: iterable (user, ts, items, clicked) sorted by ts
        self.ue = collections.defaultdict(list)
        self.gclk = collections.Counter(); self.gshow = collections.Counter()
        self.gclk1 = collections.Counter(); self.gshow1 = collections.Counter()   # round-1+ (pooled) events
        self.first_seen = {}
        self.cold_clk = collections.Counter(); self.cold_show = collections.Counter()  # on events of users with no prior click
        nclk = collections.Counter()
        for u, ts, items, c in events:
            self.ue[u].append((ts, items, c))
            pooled = ts >= R1_0
            cold = nclk[u] == 0
            for it in items:
                self.gshow[it] += 1
                if pooled: self.gshow1[it] += 1
                if cold and pooled: self.cold_show[it] += 1
                self.first_seen.setdefault(it, ts)
            if isinstance(c, str):
                self.gclk[c] += 1
                if pooled: self.gclk1[c] += 1
                if cold and pooled: self.cold_clk[c] += 1
                nclk[u] += 1

    def user(self, u):
        """per-user item stats dict: item -> dict(n, last, n1, n0, shows, lastshow, since (exposures since last click), h2h wins)"""
        ev = self.ue.get(u, [])
        st = {}
        for ts, items, c in ev:
            for it in items:
                s = st.setdefault(it, dict(n=0, last=0, n1=0, n0=0, shows=0, lastshow=0, since=0, first=ts, skips=0))
                s['shows'] += 1; s['lastshow'] = ts
                if it == c:
                    s['n'] += 1; s['last'] = ts; s['since'] = 0
                    if ts >= R1_0: s['n1'] += 1
                    else: s['n0'] += 1
                else:
                    s['since'] += 1
                    if isinstance(c, str): s['skips'] += 1   # shown, another item clicked
        return st, ev
