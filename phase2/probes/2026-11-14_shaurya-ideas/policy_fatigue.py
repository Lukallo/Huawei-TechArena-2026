"""Idea 4: per (user, item) fatigue. PREREG key (cnt, -rej, dec, last).

rej = how often the user was shown the item in a pooled slate and did not click it, after their last click on it
(Ma et al., WWW 2016: CTR drops with repeated exposure; rebounding bandits). Ties in click count go to the past click the
user has rejected least since, then to tie_decay's decayed count, then to the latest click.
"""
NAME = "fatigue tie-break"


def key(it, f, ctx):
    return (f["cnt"], -f["rej"], f["dec"], f["last"])
