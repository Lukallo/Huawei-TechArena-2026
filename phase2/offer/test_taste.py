#!/usr/bin/env python3
"""Unit checks for the taste A/B switches (no data needed, seconds): python phase2/offer/test_taste.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import offer  # noqa: E402

fails = 0


def check(ok, msg):
    global fails
    print(("ok   " if ok else "FAIL ") + msg)
    fails += 0 if ok else 1


rng = np.random.default_rng(0)
nu, ni, d = 400, 120, 6
Ut, Vt = rng.normal(size=(nu, d)), rng.normal(size=(ni, d))
u, i = [], []
for a in range(nu):
    p = np.exp(Ut[a] @ Vt.T); p /= p.sum()
    it = rng.choice(ni, 15, p=p)
    u += [a] * 15; i += list(it)
u, i = np.array(u), np.array(i)

# I4: svds seeds only flip signs (Gram identical), the bag with 1 member is the plain SVD, the bag is unit-norm and
# close to (but not equal to) the full-data geometry
V0 = offer.item_vectors(u, i, nu, ni, dim=d, seed=0)
V1 = offer.item_vectors(u, i, nu, ni, dim=d, seed=1)
check(np.allclose(V0 @ V0.T, V1 @ V1.T, atol=1e-4), "svds seed changes coordinates only (Gram identical)")
check(np.array_equal(offer.item_vectors_bag(u, i, nu, ni, 1, dim=d), V0), "vec bag of 1 == plain SVD")
Vb = offer.item_vectors_bag(u, i, nu, ni, 3, dim=d)
has = np.abs(V0).sum(1) > 0
cos = (Vb[has] * V0[has]).sum(1)
check(np.allclose(np.linalg.norm(Vb[has], axis=1), 1, atol=1e-5), "vec bag rows are unit vectors")
check(cos.mean() > 0.9 and cos.min() < 0.9999, f"vec bag aligned to the full SVD (mean cos {cos.mean():.3f}) but not equal")
Vb2 = offer.item_vectors_bag(u, i, nu, ni, 3, dim=d, seed=3)
check(not np.allclose(Vb, Vb2), "vec bag depends on the seed")

# I1 / I5 on hand-made histories
m = offer.OfferModel(extra=("repeat",), taste="all", new_items=False)
st = {"V": V0, "n_items": ni, "clk": np.ones(ni, np.float32), "imp": np.ones(ni, np.float32),
      "iclk": np.ones(ni, np.float32), "pop_order": np.arange(ni), "cooc_keys": np.zeros(0, np.int64),
      "cooc_val": np.zeros(0, np.float32), "nb": np.full((ni, 20), -1)}
old = [(5, 100 + j, 1) for j in range(3)] + [(j % 7 + 10, 200 + j, 1) for j in range(30)]   # item 5 only beyond 20
hs = [old, old[-10:], []]
hb = offer.HistBatch.from_histories(hs, ni, offer.LONG, 0)
cand = np.array([[5, 10, 99], [5, 10, 99], [5, 10, 99]])
f = m._features(st, hb, cand)
g = {k: v.reshape(3, 3) for k, v in f.items()}
check(g["in_hist"][0, 0] == 0 and g["rep_cnt_all"][0, 0] == 3, "I5: repeat beyond the last 20 counted (3), base sees 0")
check(g["rep_ago_all"][0, 0] == 30 and np.isnan(g["rep_ago_all"][0, 2]), "I5: clicks-ago over the whole history")
check(g["rep_cnt_all"][1, 1] == g["in_hist"][1, 1], "I5: within the last 20 the count equals in_hist")
check(np.isnan(g["rep_cnt_all"][2, 0]) or g["rep_cnt_all"][2, 0] == 0, "I5: empty history gives no repeats")
q_all = m._taste(st, hb)
m20 = offer.OfferModel(new_items=False)
q20 = m20._taste(st, hb)
check(not np.allclose(q_all[0], q20[0]), "I1: taste over all clicks differs when the history is > 20")
check(np.allclose(q_all[1], q20[1], atol=1e-6), "I1: identical when the history is <= 20")
m.n_items = m20.n_items = ni
check(m._hb(hs).C.shape[1] > offer.HL and m20._hb(hs).C.shape[1] == offer.HL, "I1/I5 read the long history; base does not")
print(f"test_taste: {'all passed' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
