#!/usr/bin/env python3
"""#69 two-pass vectors (SVD -> slate-softmax fine-tune -> 8-dim sphere): unit tests + a planted-world check.

    python phase2/offer/test_sphere.py            # unit + planted world (~1 min, CPU)
    python phase2/offer/test_sphere.py --synth    # + OfferModel(vectors="sphere") end to end on make_synth data
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import offer  # noqa: E402


def rows_from_events(events, n_users, n_items):
    """events: list of (user, ts, [(item, clicked), ...]) in time order -> offer.Rows with as-of click histories."""
    ev_r, it_r, ck_r, eu, et, ptr, hi, ht = [], [], [], [], [], [0], [], []
    clk = {}
    for e, (u, t, shown) in enumerate(events):
        for i, c in shown:
            ev_r.append(e); it_r.append(i); ck_r.append(c)
        eu.append(u); et.append(t)
        h = clk.get(u, [])
        hi += [x[0] for x in h]; ht += [x[1] for x in h]
        ptr.append(len(hi))
        clk.setdefault(u, []).extend((i, t) for i, c in shown if c > 0)
    a = lambda x, dt=np.int64: np.array(x, dt)  # noqa: E731
    return offer.Rows(a(ev_r), a(it_r), a(ck_r, np.int8), a(eu), a(et), a(ptr), a(hi), a(ht), n_users, n_items)


def test_slates():
    ev = [(0, 10, [(1, 0), (2, 1), (3, 0)]),            # 1 click
          (0, 20, [(4, 1), (5, 1), (6, 0), (7, 0)]),    # 2 clicks -> 2 examples, the other click masked
          (1, 30, [(1, 0), (2, 0)]),                    # no click -> one no-click example (pos = K)
          (0, 40, [(8, -1), (9, -1)])]                  # unlabelled -> ignored
    sl = offer.slates_from_rows(rows_from_events(ev, 2, 10), hl=4)
    K = sl.cand.shape[1]
    assert K == 4 and len(sl) == 4, (K, len(sl))
    got = sorted(zip(sl.cand.tolist(), sl.pos.tolist(), sl.hist.tolist()))
    want = sorted([([1, 2, 3, -1], 1, [-1, -1, -1, -1]),
                   ([4, -1, 6, 7], 0, [-1, -1, -1, 2]),
                   ([-1, 5, 6, 7], 1, [-1, -1, -1, 2]),
                   ([1, 2, -1, -1], 4, [-1, -1, -1, -1])])
    assert got == want, got
    # history keeps the most recent hl clicks, oldest first, right-aligned
    ev2 = [(0, t, [(t % 10, 1), ((t + 1) % 10, 0)]) for t in range(7)]
    sl2 = offer.slates_from_rows(rows_from_events(ev2, 1, 10), hl=3)
    last = sl2.hist[np.argmax(sl2.ts)]
    assert last.tolist() == [3, 4, 5], last
    print("slates_from_rows: ok")


def test_grad():
    rng = np.random.default_rng(0)
    NI, d, B, K = 12, 3, 7, 5
    V = rng.standard_normal((NI, d))
    b = rng.standard_normal(NI) * 0.3
    b0 = np.array([0.2])
    C = rng.integers(0, NI, (B, K)); C[0, 3:] = -1; C[2, 4] = -1
    h = rng.integers(0, NI, (B, 4)); h[1] = -1; h[3, :2] = -1
    pos = np.array([0, 1, 2, 5, 4, 3, 0]); pos[0] = 1
    reg = 0.0
    f = lambda V_, b_, b0_: offer.slate_loss_grad(V_, b_, b0_, C, h, pos, reg)[0]  # noqa: E731
    _, gV, gb, gb0 = offer.slate_loss_grad(V, b, b0, C, h, pos, reg)
    eps = 1e-6
    for (arr, g) in ((V, gV), (b, gb), (b0, gb0)):
        num = np.zeros_like(arr)
        for ix in np.ndindex(arr.shape):
            old = arr[ix]
            arr[ix] = old + eps; up = f(V, b, b0)
            arr[ix] = old - eps; dn = f(V, b, b0)
            arr[ix] = old
            num[ix] = (up - dn) / (2 * eps)
        err = np.abs(num - g).max()
        assert err < 1e-6, (arr.shape, err)
    print("slate_loss_grad: finite differences ok")


def planted_world(n_users=1500, n_items=600, d=8, ev_per_user=30, kappa=6.0, seed=0):
    """Users and items on S^{d-1}; slates of 5..12 random items; choice ∝ exp(kappa u.v + pop), none option."""
    rng = np.random.default_rng(seed)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)  # noqa: E731
    U, I = unit(rng.standard_normal((n_users, d))), unit(rng.standard_normal((n_items, d)))
    pop = rng.normal(0, 0.7, n_items)
    events = []
    for t in range(ev_per_user):
        for u in rng.permutation(n_users):
            k = int(rng.integers(5, 13))
            s = rng.choice(n_items, k, replace=False)
            z = np.r_[kappa * I[s] @ U[u] + pop[s], 2.5]
            p = np.exp(z - z.max()); p /= p.sum()
            c = rng.choice(k + 1, p=p)
            events.append((int(u), t * 10_000 + int(u), [(int(i), int(j == c)) for j, i in enumerate(s)]))
    return rows_from_events(events, n_users, n_items), U, I


def chosen_share(V, sl):
    """Top-1 share on clicked slates: argmax_j cos(mean_h V[h], V[j]) == the clicked item (users with history)."""
    m = (sl.pos < sl.cand.shape[1]) & (sl.hist >= 0).any(1)
    C, h, pos = sl.cand[m], sl.hist[m], sl.pos[m]
    q = offer._unit((V[np.maximum(h, 0)] * (h >= 0)[..., None]).sum(1))
    z = np.where(C >= 0, np.einsum("bd,bkd->bk", q, offer._unit(V[np.maximum(C, 0)])), -np.inf)
    return float((z.argmax(1) == pos).mean())


def test_planted():
    rows, U, I = planted_world()
    sl = offer.slates_from_rows(rows)
    t_cut = np.quantile(sl.ts, 0.8)
    tr, te = sl.subset(sl.ts < t_cut), sl.subset(sl.ts >= t_cut)
    cu, ci, ct = offer.click_log(rows)
    c = ct < t_cut
    res = {"true": chosen_share(I, te)}
    res["svd12 (current)"] = chosen_share(offer.item_vectors(cu[c], ci[c], rows.n_users, rows.n_items), te)
    V0 = offer.item_vectors(cu[c], ci[c], rows.n_users, rows.n_items, 14, 0.4, 0.35, 0, log_counts=True)
    res["init (svd14 log)"] = chosen_share(V0, te)
    V, b, b0, _ = offer.finetune_slates(V0, tr, epochs=8)
    V[np.linalg.norm(V0, axis=1) <= 1e-9] = 0
    Vs, spec = offer.sphere_project(V, 8)
    res["ft"], res["sphere"] = chosen_share(V, te), chosen_share(Vs, te)
    nll = lambda V_, b_, b0_: offer.slate_loss_grad(V_, b_, np.array([b0_], F32), te.cand, te.hist, te.pos)[0]  # noqa
    F32 = np.float32
    l0 = nll((V0 * 3).astype(F32), np.zeros(len(V0), F32), 0.0)
    l1 = nll(V, b, b0)
    print("planted world, held-out chosen share (top-1 of the clicked slate):",
          {k: round(v, 4) for k, v in res.items()})
    print(f"  held-out slate NLL: init {l0:.4f} -> fine-tuned {l1:.4f}")
    print("  spectrum of the fine-tuned vectors:", [round(float(x), 4) for x in spec[:12]])
    # mechanics, not the decision: the fine-tune must learn from the slates (held-out loss and share vs its own init);
    # whether it beats the current 12-dim SVD is #69's paired comparison on round-1 data, not this world's
    assert l1 < l0 - 0.2, (l0, l1)
    assert res["ft"] > res["init (svd14 log)"] + 0.01 and res["sphere"] > res["init (svd14 log)"] + 0.01, res
    assert res["sphere"] >= res["ft"] - 0.005, res          # an 8-dim world: the cut to 8 must not hurt
    assert spec[7] > 1.15 * spec[8], spec[:10]              # ... and the spectrum shows the 8-dim structure
    print("planted world: ok")


def test_synth_model():
    with tempfile.TemporaryDirectory() as D:
        subprocess.run([sys.executable, os.path.join(REPO, "make_synth.py"), "--out", D, "--users", "600",
                        "--items", "400", "--seed", "3"], check=True, capture_output=True)
        L = offer.load_phase1([f"{D}/train.csv"])
        tr = L.rows[0]
        for vec in ("svd", "sphere"):
            m = offer.OfferModel(vectors=vec, device="cpu", max_rounds=60, lib="lgb").fit(tr)
            d = m.st["V"].shape[1]
            assert d == (8 if vec == "sphere" else 12), (vec, d)
            ev = np.arange(min(200, len(tr.ev_ts)))
            H = offer.histories_from_rows(tr, ev)
            offer.set_model(m)
            cand = offer.candidates(H, k=20)
            S = offer.score(H, cand)
            assert np.isfinite(S[cand >= 0]).all(), vec
            print(f"OfferModel(vectors={vec!r}) on make_synth: V {m.st['V'].shape}, scores ok")
            if vec == "sphere":
                print("  vec_info:", [{k: v for k, v in x.items() if k != "spectrum"} for x in m.vec_info])
                sys.path.insert(0, os.path.join(REPO, "venue", "agents"))
                import venue_offer as vo
                with tempfile.TemporaryDirectory() as N:
                    vo.export_native(m, N)
                    m2 = vo.load_native(N)
                assert m2.cfg["vectors"] == "sphere" and np.array_equal(m2.st["V"], m.st["V"])
                offer.set_model(m2)
                S2 = offer.score(H, cand)
                assert np.allclose(S2[cand >= 0], S[cand >= 0], atol=1e-5), "native round trip changed scores"
                print("  native export / load: identical scores")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", action="store_true", help="also fit OfferModel end to end on make_synth data")
    a = ap.parse_args()
    test_slates()
    test_grad()
    test_planted()
    if a.synth:
        test_synth_model()
    print("ALL OK")
