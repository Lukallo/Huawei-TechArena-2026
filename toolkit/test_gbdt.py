#!/usr/bin/env python3
"""toolkit/gbdt.py: every installed library, binary + multiclass, GPU->CPU fallback, auto chain, save/load.

    N_THREADS=2 python toolkit/test_gbdt.py        (~10 s on CPU; missing libraries are skipped)
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from toolkit import gbdt  # noqa: E402
from toolkit.valid import AUC  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((6000, 6)).astype(np.float32)
    y = (X[:, 0] + .5 * X[:, 1] + rng.standard_normal(6000) > 0).astype(int)
    y3 = np.searchsorted([-.5, .5], X[:, 0] + rng.standard_normal(6000) * .5)
    libs = [lb for lb in ("lgb", "xgb", "cat") if gbdt.available(lb)] + ["auto"]
    for lib in libs:
        m = gbdt.fit(X[:4000], y[:4000], X[4000:5000], y[4000:5000], lib=lib, device="gpu", rounds=200, early_stop=50)
        p = gbdt.predict(m, X[5000:])
        pp = gbdt.predict(m, X[5000:], raw=False)
        assert ((pp > 0) & (pp < 1)).all(), lib
        assert np.allclose(1 / (1 + np.exp(-p)), pp, atol=1e-6), f"{lib}: raw / prob mismatch"
        auc = AUC(y[5000:], p)()
        assert auc > 0.8, (lib, auc)
        with tempfile.TemporaryDirectory() as d:
            gbdt.save(m, d + "/m")
            assert np.allclose(gbdt.predict(gbdt.load(d + "/m"), X[5000:]), p, atol=1e-5), f"{lib}: save/load"
        mm = gbdt.fit(X[:4000], y3[:4000], X[4000:5000], y3[4000:5000], task="multiclass", lib=lib, device="cpu",
                      rounds=200, early_stop=50)
        P = gbdt.predict(mm, X[5000:], raw=False)
        assert P.shape == (1000, 3) and np.allclose(P.sum(1), 1), lib
        assert (P.argmax(1) == y3[5000:]).mean() > 0.65, lib
        with tempfile.TemporaryDirectory() as d:
            gbdt.save(mm, d + "/m")
            assert np.allclose(gbdt.predict(gbdt.load(d + "/m"), X[5000:], raw=False), P, atol=1e-5), f"{lib}: multi save"
        print(f"PASS {lib:4s} -> {m[0]}: AUC {auc:.4f}, multiclass acc {(P.argmax(1) == y3[5000:]).mean():.3f}")
    # missing libraries are skipped, so the GPU chain may hold no GPU attempt at all: require only a non-empty chain
    # that ends on CPU (the fallback), and a CPU chain that is CPU only
    gpu_chain, cpu_chain = gbdt.chain_for("auto", "gpu"), gbdt.chain_for("auto", "cpu")
    assert gpu_chain and gpu_chain[-1][1] == "cpu", gpu_chain
    assert cpu_chain and all(d == "cpu" for _, d in cpu_chain), cpu_chain
    print("all gbdt checks passed")


if __name__ == "__main__":
    main()
