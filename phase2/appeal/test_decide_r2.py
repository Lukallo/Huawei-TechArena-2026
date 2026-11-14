"""Self-test for decide_r2.py's #112 null-adjusted alpha rule and #113 CSV preds.  python phase2/appeal/test_decide_r2.py"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PASSED = 0


def check(name, cond):
    global PASSED
    if not cond:
        raise SystemExit(f"FAIL {name}")
    PASSED += 1
    print(f"ok   {name}")


def make_input(d, n=600):
    d.mkdir()
    x = pd.DataFrame({"rowid": [f"r{i}" for i in range(n)], "user_id": [f"u{i % 200}" for i in range(n)],
                      "timestamp": 10_000 + np.arange(n)})
    x.to_csv(d / "x_pred.csv", index=False)
    items = ["pop", "rare"] + [f"a{j}" for j in range(13)] + [f"b{j}" for j in range(17)]
    pd.DataFrame({"itemID": items, "valid_from": [0] * 30 + [5_000, 5_000], "valid_to": 20_000}).to_csv(
        d / "catalog.csv", index=False)
    fb = [{"event_id": f"f{i}", "user_id": f"u{i % 150}", "timestamp": i, "displayed_items": ["pop", "rare", "a1"],
           "clicked_item": ["pop", "rare", None][i % 3]} for i in range(300)]          # u150..u199 = new users
    with open(d / "feedback.jsonl", "w") as f:
        for e in fb:
            f.write(json.dumps(e) + "\n")
    return x


def labels(d, appeal, n=600):
    rows, rng = [], np.random.default_rng(7)
    for i in range(n):
        shown = ["pop", f"a{i % 13}"] if i % 2 == 0 else ["rare"] + [f"b{(i + j) % 17}" for j in range(5)]
        w = np.ones(len(shown))
        if i % 2 == 0:
            w[0] *= appeal
        pick = shown[rng.choice(len(shown), p=w / w.sum())]
        for it in shown:
            rows.append((f"q{i}", f"u{i % 200}", 10_000 + i, it, int(it == pick)))
    f = d / f"lab_{appeal}.csv"
    pd.DataFrame(rows, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"]).to_csv(f, index=False)
    return f


def run(inp, lab, *preds):
    r = subprocess.run([sys.executable, str(HERE / "decide_r2.py"), str(inp), str(lab), *map(str, preds)],
                       capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        x = make_input(t / "in")
        pa, pb = t / "A.csv", t / "B.csv"                        # A = alpha 0 offers 'rare', B = alpha 1 offers 'pop'
        pd.DataFrame({"rowid": x.rowid, "itemID": "rare"}).to_csv(pa, index=False)
        pd.DataFrame({"rowid": x.rowid, "itemID": "pop"}).to_csv(pb, index=False)

        rc, out = run(t / "in", labels(t, 1.0), pa, pb)
        check("runs with only A and B, CSV preds (#113)", rc == 0 and "V(A)" in out and "V(B)" in out)
        line = [s for s in out.splitlines() if s.startswith("V(B)-V(A)")][0]
        check("null case: raw diff large and positive (the bias)", float(line.split()[1]) > 0.2)
        check("null case: #112 rule says NO GO", "NO GO: keep alpha 0" in out)

        rc, out = run(t / "in", labels(t, 4.0), pa, pb)
        check("real appeal: #112 rule says GO", rc == 0 and "GO alpha 1" in out and "NO GO" not in out)

        pj = t / "A.json"
        pj.write_text(json.dumps(dict(zip(x.rowid, ["rare"] * len(x)))))
        rc, out2 = run(t / "in", labels(t, 4.0), pj, pb)
        check("JSON preds still accepted", rc == 0 and "GO alpha 1" in out2)
        rc, out3 = run(t / "in", labels(t, 4.0), pa)
        check("refuses without predsB", rc != 0 and "predsB" in out3)
    print(f"{PASSED}/{PASSED} passed")


if __name__ == "__main__":
    main()
