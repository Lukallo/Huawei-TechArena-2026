"""Self-test for phase2/kmodel (decide_k.py, run_k.py) on synthetic pooled slates.  python phase2/kmodel/test_decide_k.py"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import decide_k  # noqa: E402

PASSED = 0


def check(name, cond):
    global PASSED
    if not cond:
        raise SystemExit(f"FAIL {name}")
    PASSED += 1
    print(f"ok   {name}")


def main():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        n = 600
        x = pd.DataFrame({"rowid": [f"r{i}" for i in range(n)], "user_id": [f"u{i % 200}" for i in range(n)],
                          "timestamp": np.arange(n) + 10_000})
        x.to_csv(t / "x_pred.csv", index=False)
        pd.DataFrame({"user_id": [f"u{i}" for i in range(100)], "event_id": "e", "itemID": "i", "clicked": 0,
                      "timestamp": 0}).to_csv(t / "feedback_long.csv", index=False)     # users u0..u99 warm
        # pooled slates: 'good' is picked 60 % of the time it's shown, 'bad' 20 %, others fill the rest
        lab = []
        for i in range(n):
            shown = ["good", "bad", f"o{i % 30}"]
            r = rng.random()
            pick = "good" if r < 0.6 else ("bad" if r < 0.8 else shown[2])
            if rng.random() < 0.3:
                pick = None                                     # no click on 30 % of events
            for it in shown:
                lab.append((f"ev{i}", f"u{i % 200}", 10_000 + i, it, int(it == pick)))
        pd.DataFrame(lab, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"]).to_csv(t / "lab.csv", index=False)

        def preds(name, item):
            pd.DataFrame({"rowid": x.rowid, "itemID": item}).to_csv(t / f"{name}.csv", index=False)
            return str(t / f"{name}.csv")

        P = {"k10": preds("k10", "good"), "k20": preds("k20", "never_shown"), "k50": preds("k50", "bad")}
        out = decide_k.decide(t, t / "lab.csv", P)
        pol, dif = out["policies"], out["diffs_vs_base"]
        rawp = out["raw"]["policies"]
        check("raw V(good) ~ 0.6 share given click (no-click drawn independently)", abs(rawp["k10"] - 0.6) < 0.06)
        check("adj V(good) ~ 1.8 (= 0.6 x 3-item slates; 1.0 = random pick, #112)", abs(pol["k10"]["V"] - 1.8) < 0.2)
        check("V(bad) lower than V(good)", pol["k50"]["V"] < pol["k10"]["V"] - 0.9)
        # #112 null control: random pick within each slate -> the rule must not fire
        outn = decide_k.decide(t, t / "lab.csv", P, null=True)
        check("null labels: decision stays k50", outn["decision"] == "k50")
        check("null labels: adj V(good) ~ 1.0", abs(outn["policies"]["k10"]["V"] - 1.0) < 0.2)
        check("coverage: good 1.0, never_shown 0.0", pol["k10"]["coverage"] == 1.0 and pol["k20"]["coverage"] == 0.0)
        check("uncovered policy gets the base's neutral fill", abs(pol["k20"]["V"] - pol["k50"]["V"]) < 1e-9)
        check("k10 eligible, k20 not (coverage)", dif["k10"]["eligible"] and not dif["k20"]["eligible"])
        check("decision k10", out["decision"] == "k10")
        check("cold/warm split present", "V_cold" in pol["k10"] and "V_warm" in pol["k10"])
        check("concentration reported", pol["k10"]["distinct_offers"] == 1 and pol["k10"]["top_item_share"] == 1.0)

        # null: identical policies -> keep the base
        out2 = decide_k.decide(t, t / "lab.csv", {"k10": P["k50"], "k50": P["k50"]})
        check("identical policies -> keep k50", out2["decision"] == "k50" and out2["diffs_vs_base"]["k10"]["diff"] == 0)

        # JSONL labels give the same V
        lg = pd.read_csv(t / "lab.csv", dtype=str)
        ev = []
        for eid, g in lg.groupby("event_id", sort=False):
            pk = g.loc[g.clicked == "1", "itemID"]
            ev.append({"event_id": eid, "user_id": g.user_id.iloc[0], "timestamp": int(g.timestamp.iloc[0]),
                       "displayed_items": list(g.itemID), "clicked_item": pk.iloc[0] if len(pk) else None})
        pd.DataFrame(ev).to_json(t / "lab.jsonl", orient="records", lines=True)
        out3 = decide_k.decide(t, t / "lab.jsonl", P)
        check("jsonl labels: same V", out3["policies"]["k10"]["V"] == pol["k10"]["V"])

        # run_k.py: one fresh process per k, SOLUTION_K_MODEL reaches the solution, --alpha passed through
        sol = t / "sol"
        sol.mkdir()
        (sol / "solution.py").write_text(
            "import csv, os\n"
            "def predict(data_dir, batch_size=256):\n"
            "    k = os.environ.get('SOLUTION_K_MODEL'); a = os.environ.get('SOLUTION_APPEAL_ALPHA', 'none')\n"
            "    rows = list(csv.DictReader(open(os.path.join(data_dir, 'x_pred.csv'))))\n"
            "    for i in range(0, len(rows), batch_size):\n"
            "        yield [(r['rowid'], f'itm_k{k}_a{a}') for r in rows[i:i + batch_size]]\n")
        r = subprocess.run([sys.executable, str(HERE / "run_k.py"), str(sol), str(t), str(t / "out"),
                            "--k", "10,50", "--alpha", "1.0"], capture_output=True, text=True)
        check("run_k refuses --alpha on a solution without appeal_alpha / item_ctr.json (#113)",
              r.returncode != 0 and "cannot take effect" in (r.stderr + r.stdout))
        (sol / "solution.py").write_text((sol / "solution.py").read_text() + 'SETTINGS = {"appeal_alpha": 0.0}\n')
        (sol / "item_ctr.json").write_text("{}")
        r = subprocess.run([sys.executable, str(HERE / "run_k.py"), str(sol), str(t), str(t / "out"),
                            "--k", "10,50", "--alpha", "1.0"], capture_output=True, text=True)
        check("run_k runs", r.returncode == 0 and "FAILED" not in r.stdout)
        p10 = pd.read_csv(t / "out" / "preds_k10.csv", dtype=str)
        p50 = pd.read_csv(t / "out" / "preds_k50.csv", dtype=str)
        check("run_k: env reaches each run", len(p10) == n and set(p10.itemID) == {"itm_k10_a1.0"}
              and set(p50.itemID) == {"itm_k50_a1.0"})
        r = subprocess.run([sys.executable, str(HERE / "decide_k.py"), str(t), str(t / "lab.csv"),
                            f"k10={P['k10']}", f"k50={P['k50']}"], capture_output=True, text=True)
        check("decide CLI prints the decision", r.returncode == 0 and "DECISION: k10" in r.stdout)
    print(f"{PASSED}/{PASSED} passed")


if __name__ == "__main__":
    main()
