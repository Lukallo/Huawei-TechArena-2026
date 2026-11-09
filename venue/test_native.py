#!/usr/bin/env python3
"""Native model round trip: fit lane A (phase2/offer, whatever version is in this tree) -> venue_offer.export_native
-> load_native in a FRESH process -> identical candidates and scores (score, and score_types if the model has it).

  python venue/test_native.py [--tmp DIR]

Also checks that the bundle files are native only (no pickle: model_state.npz loads with allow_pickle=False, the
GBDTs are text/json/cbm) and that every attribute survived (same keys, same array contents).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(HERE, "agents"), os.path.join(REPO, "phase2", "offer"), os.path.join(REPO, "phase2",
                                                                                                  "market"), REPO]

CHILD = r'''
import json, sys, numpy as np
sys.path[:0] = sys.argv[3].split("|")
import venue_offer as vo
m = vo.load_native(sys.argv[1])
hs = json.load(open(sys.argv[2]))
hs = [[tuple(x) for x in h] for h in hs]
cand = m.candidates(hs, 50)
out = {"cand": cand, "p": m.score(hs, cand)}
if hasattr(m, "score_types"):
    t = m.score_types(hs, cand); out["types"] = np.stack([t[k] for k in sorted(t)]) if isinstance(t, dict) else np.asarray(t, float)
np.savez(sys.argv[1] + "/child_scores.npz", **out)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=None)
    a = ap.parse_args()
    tmp = a.tmp or tempfile.mkdtemp(prefix="native_", dir=os.environ.get("VENUE_WORK"))
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    import sim
    import venue_offer as vo
    w, hist = sim.World.generate(800, 300, 0)
    m = vo.fit_model(hist, [], w.n_items, max_rounds=200)
    rng = np.random.default_rng(1)
    hs = []
    for k in range(200):                           # include unknown (new) items and empty histories
        n = int(rng.integers(0, 15))
        it = rng.integers(0, w.n_items + 20, n)
        hs.append([(int(i), 1737331200 + 60 * j, 1) for j, i in enumerate(it)])
    cand = m.candidates(hs, 50)
    p = m.score(hs, cand)
    types = None
    if hasattr(m, "score_types"):
        t = m.score_types(hs, cand)
        types = np.stack([t[k] for k in sorted(t)]) if isinstance(t, dict) else np.asarray(t, float)
    d = os.path.join(tmp, "bundle")
    os.makedirs(d)
    vo.export_native(m, d)
    files = sorted(os.listdir(d))
    ok = True
    bad = [f for f in files if f.endswith((".pkl", ".pickle", ".joblib"))]
    print(f"files: {files}")
    if bad:
        print(f"FAIL pickles in the export: {bad}")
        ok = False
    with np.load(os.path.join(d, "model_state.npz"), allow_pickle=False) as z:
        print(f"model_state.npz: {len(z.files)} arrays, allow_pickle=False OK")
    hp = os.path.join(tmp, "hs.json")
    json.dump(hs, open(hp, "w"))
    paths = "|".join([os.path.join(HERE, "agents"), os.path.join(REPO, "phase2", "offer"), REPO])
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, "-c", CHILD, d, hp, paths], env=env, capture_output=True, text=True)
    if r.returncode:
        print("FAIL load/score in a fresh process:\n" + r.stderr[-2000:])
        return 1
    z = np.load(os.path.join(d, "child_scores.npz"))
    same_c = np.array_equal(z["cand"], cand)
    same_p = np.array_equal(z["p"], p)
    print(f"{'PASS' if same_c else 'FAIL'} candidates identical ({cand.shape})")
    print(f"{'PASS' if same_p else 'FAIL'} scores identical (max |diff| "
          f"{np.nanmax(np.abs(np.where(np.isfinite(p), z['p'] - p, 0))):.3g})")
    ok &= same_c and same_p
    if types is not None:
        same_t = np.array_equal(z["types"], types, equal_nan=True)
        print(f"{'PASS' if same_t else 'FAIL'} score_types identical {types.shape}")
        ok &= same_t
    m2 = vo.load_native(d)                         # every attribute survived
    k1, k2 = sorted(vars(m)), sorted(vars(m2))
    same_k = k1 == k2
    print(f"{'PASS' if same_k else 'FAIL'} attributes {len(k1)} -> {len(k2)}"
          + ("" if same_k else f": missing {sorted(set(k1) - set(k2))}, extra {sorted(set(k2) - set(k1))}"))
    ok &= same_k
    st1 = {k: v for k, v in m.st.items() if not str(k).startswith("_")}
    same_st = all(np.array_equal(np.asarray(v), np.asarray(m2.st[k])) for k, v in st1.items())
    print(f"{'PASS' if same_st else 'FAIL'} model state ({len(st1)} entries) identical")
    ok &= same_st
    print("NATIVE PASS" if ok else "NATIVE FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
