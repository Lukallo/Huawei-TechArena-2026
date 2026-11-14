"""Self-test for toolkit/slatenet.py: synthetic choice data with a known signal. Run FIRST on the venue GPU (~30 s).
python toolkit/test_slatenet.py            (uses CUDA if available; also tests bf16 autocast on CUDA)"""
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from toolkit.slatenet import device, fit, load, predict, save  # noqa: E402


def _data(n=6000, K=8, F=6, NI=200, L=10, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, K, F)).astype(np.float32)
    cand = rng.integers(0, NI, size=(n, K))
    hist = rng.integers(0, NI + 1, size=(n, L))           # NI = padding
    mask = np.ones((n, K), bool)
    mask[: n // 3, K - 2:] = False                           # a third of slates have only K-2 real candidates
    u = 1.5 * x[..., 0] + 0.7 * x[..., 1] * x[..., 2]
    u = np.where(mask, u, -np.inf)
    full = np.concatenate([u, np.full((n, 1), 1.0)], 1)     # no-click utility 1.0
    pr = np.exp(full - full.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    ch = np.array([rng.choice(K + 1, p=p) for p in pr])
    y = np.zeros((n, K), np.float32)
    hit = ch < K
    y[np.flatnonzero(hit), ch[hit]] = 1
    return dict(x=x, cand=cand, hist=hist, mask=mask), y, NI


def _split(D, a, b):
    return {k: v[a:b] for k, v in D.items()}


def _ll(y, p, mask):
    # choice log-likelihood per slate, including no-click
    pc = np.where(y.sum(1) > 0, (p * y).sum(1), 1 - p.sum(1))
    return float(np.log(np.clip(pc, 1e-9, 1)).mean())


def main():
    print("device:", device(), torch.__version__)
    D, y, NI = _data()
    tr, va = _split(D, 0, 5000), _split(D, 5000, 6000)
    for loss in ("mnl", "bce", "list"):
        t = time.monotonic()
        m = fit(tr, y[:5000], val=(va, y[5000:]), loss=loss, epochs=4, n_items=NI, d=32, verbose=False)
        p = predict(m, va)
        assert p.shape == y[5000:].shape and np.isfinite(p).all()
        assert (p[~va["mask"]] == 0).all(), "padding must get 0"
        if loss == "mnl":
            ll, ll0 = _ll(y[5000:], p, va["mask"]), _ll(y[5000:], np.full_like(p, 1 / 9) * va["mask"], va["mask"])
            print(f"  mnl: val choice-LL {ll:.3f} vs uniform {ll0:.3f}")
            assert ll > ll0 + 0.1, "MNL did not learn the signal"
            assert (p.sum(1) < 1).all()
        print(f"PASS {loss} ({time.monotonic() - t:.1f}s)")
    # no history / no item ids path
    m = fit({"x": tr["x"], "mask": tr["mask"]}, y[:5000], loss="mnl", epochs=1, verbose=False)
    predict(m, {"x": va["x"], "mask": va["mask"]})
    print("PASS features-only")
    with tempfile.TemporaryDirectory() as d:
        save(m, d + "/m.pt")
        assert np.allclose(predict(load(d + "/m.pt"), {"x": va["x"], "mask": va["mask"]}),
                           predict(m, {"x": va["x"], "mask": va["mask"]}), atol=1e-5)
    print("PASS save/load")
    if device().type == "cuda":
        m = fit(tr, y[:5000], loss="mnl", epochs=2, n_items=NI, amp="bf16", verbose=False)
        assert np.isfinite(predict(m, va)).all()
        print("PASS bf16 autocast on CUDA")
    else:
        print("SKIP bf16 (no CUDA here): run this file on the venue GPU before using amp='bf16'")


if __name__ == "__main__":
    main()
