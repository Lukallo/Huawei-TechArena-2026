#!/usr/bin/env python3
"""#74: the model's rows are yielded highest top-item score first; guard + dedupe unchanged.

    python venue/solution/test_conf_order.py        # ~5 s, no build, no model files, any OS

Drives solution.Solver directly with a stub model (fixed per-row confidences), so it needs no build_zip / fcntl.
"""
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

N, N_ITEMS, T0 = 3000, 40, 1_736_380_800


def make_round(d):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "catalog.csv"), "w", newline="") as f:
        f.write("itemID,valid_from,valid_to\n")
        for i in range(N_ITEMS):
            f.write(f"itm_{i},{T0},{T0 + 10 * 86400}\n")
    with open(os.path.join(d, "x_pred.csv"), "w", newline="") as f:
        f.write("rowid,user_id,timestamp\n")
        for r in range(N):
            f.write(f"r_{r:05d},usr_{r % 700},{T0 + 3600 + r}\n")


def run(d, conf, settings=None, fail_after=None, nan_rows=()):
    """Run Solver with a stub model: row r's top item is itm_{r % N_ITEMS} with score conf[r] (rows in nan_rows:
    no valid candidate). fail_after: the stub raises on the chunk after that many scored rows."""
    import solution as S
    s = dict(S.SETTINGS, budget_s=1e9, margin_s=0.0, early_s=1e9, model_chunk=512)
    s.update(settings or {})
    sv = S.Solver(d, s)
    sv._work = lambda box: box.update(model=object())
    scored = [0]

    def score_rows(m, idx):
        if fail_after is not None and scored[0] >= fail_after:
            raise RuntimeError("stub model: boom")
        scored[0] += len(idx)
        rid = [int(sv.x["rowout"][i].split("_")[1]) for i in idx]
        ranked = [[] if r in nan_rows else [f"itm_{r % N_ITEMS}"] for r in rid]
        c = np.array([-np.inf if r in nan_rows else conf[r] for r in rid])
        return ranked, c

    sv.score_rows = score_rows
    out = [p for b in sv.run(256) for p in b]
    return out, sv


def check_exactly_once(out):
    ids = [r for r, _ in out]
    assert len(ids) == N and len(set(ids)) == N, (len(ids), len(set(ids)))
    assert all(it.startswith("itm_") for _, it in out)


def main():
    d = tempfile.mkdtemp()
    try:
        make_round(os.path.join(d, "r"))
        d = os.path.join(d, "r")
        rng = np.random.default_rng(0)
        conf = rng.random(N)

        # 1) default: one flush at the end -> the whole yield is in descending confidence
        out, sv = run(d, conf)
        check_exactly_once(out)
        got = np.array([conf[int(r.split("_")[1])] for r, _ in out])
        assert (np.diff(got) <= 0).all(), "not in descending confidence"
        assert [it for r, it in out[:3]] == [f"itm_{int(r.split('_')[1]) % N_ITEMS}" for r, _ in out[:3]]
        assert sv.stats["flushes"] == 1, sv.stats
        print(f"PASS conf_order default: {N} rows once each, descending confidence, {sv.stats['flushes']} flush")

        # 2) conf_order 0 -> the old behaviour, row order
        out0, sv0 = run(d, conf, {"conf_order": 0})
        check_exactly_once(out0)
        assert [r for r, _ in out0] == [f"r_{r:05d}" for r in range(N)], "conf_order 0 must keep row order"
        assert {r: it for r, it in out0} == {r: it for r, it in out}, "the order changed a pick"
        print("PASS conf_order 0: row order, identical picks")

        # 3) hold_s 0 -> a flush per chunk: descending within each chunk, chunks in scoring order
        outh, svh = run(d, conf, {"hold_s": 0.0})
        check_exactly_once(outh)
        assert svh.stats["flushes"] > 1, svh.stats
        rid = np.array([int(r.split("_")[1]) for r, _ in outh])
        first = rid[:256]                                     # chunk 0 = rows 0..255 (chunk0 = 256)
        assert set(first) == set(range(256)) and (np.diff(conf[first]) <= 0).all()
        print(f"PASS hold_s 0: {svh.stats['flushes']} flushes, each chunk descending")

        # 4) rows with no valid model pick (-inf) come last, with the fallback answer
        nan_rows = set(range(0, N, 10))
        outn, _ = run(d, conf, nan_rows=nan_rows)
        check_exactly_once(outn)
        tail = {int(r.split("_")[1]) for r, _ in outn[-len(nan_rows):]}
        assert tail == nan_rows, "rows without a valid model pick must be yielded last"
        print("PASS -inf rows last")

        # 5) the model dies mid-run: the held (scored) rows are yielded before the fallback rows, none lost
        outf, svf = run(d, conf, fail_after=256 + 512)
        check_exactly_once(outf)
        k = svf.stats["model_rows"]
        assert k == 256 + 512, svf.stats
        head = np.array([int(r.split("_")[1]) for r, _ in outf[:k]])
        assert set(head) == set(range(k)) and (np.diff(conf[head]) <= 0).all(), "held rows lost or unordered"
        assert all(it == f"itm_{int(r.split('_')[1]) % N_ITEMS}" for r, it in outf[:k]), "held picks replaced"
        print(f"PASS model failure: {k} scored rows yielded first in descending confidence, then the fallback")
        print("ALL OK")
    finally:
        shutil.rmtree(os.path.dirname(d), ignore_errors=True)


if __name__ == "__main__":
    main()
