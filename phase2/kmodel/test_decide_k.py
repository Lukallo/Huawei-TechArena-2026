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
        check("V(good) ~ 0.6 share given click (no-click drawn independently)", abs(pol["k10"]["V"] - 0.6) < 0.06)
        check("V(bad) lower than V(good)", pol["k50"]["V"] < pol["k10"]["V"] - 0.3)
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
        (sol / "item_ctr.json").write_text("{}")
        (sol / "solution.py").write_text(
            "import csv, os\n"
            "HERE = os.path.dirname(os.path.abspath(__file__))\n"
            "SETTINGS = {'k_model': 50, 'appeal_alpha': 0.0}\n"
            "def model_dir():\n"
            "    return HERE\n"
            "def predict(data_dir, batch_size=256):\n"
            "    k = os.environ.get('SOLUTION_K_MODEL'); a = os.environ.get('SOLUTION_APPEAL_ALPHA', 'none')\n"
            "    rows = list(csv.DictReader(open(os.path.join(data_dir, 'x_pred.csv'))))\n"
            "    for i in range(0, len(rows), batch_size):\n"
            "        yield [(r['rowid'], f'itm_k{k}_a{a}') for r in rows[i:i + batch_size]]\n")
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

        # #113: a round-1-style zip (no appeal_alpha in SETTINGS) must refuse --alpha, not write alpha-0 offers
        old = t / "sol_v21"
        old.mkdir()
        (old / "solution.py").write_text((sol / "solution.py").read_text().replace(", 'appeal_alpha': 0.0", ""))
        r = subprocess.run([sys.executable, str(HERE / "run_k.py"), str(old), str(t), str(t / "out_old"),
                            "--k", "10,50", "--alpha", "1.0"], capture_output=True, text=True)
        check("#113 --alpha on a zip without appeal_alpha: hard error, no offers written",
              r.returncode != 0 and "appeal_alpha" in (r.stderr + r.stdout)
              and not list((t / "out_old").glob("preds_*.csv")))
        r = subprocess.run([sys.executable, str(HERE / "run_k.py"), str(old), str(t), str(t / "out_old2"), "--k", "10"],
                           capture_output=True, text=True)
        check("#113 same zip without --alpha still runs", r.returncode == 0 and (t / "out_old2" / "preds_k10.csv").exists())
        noctr = t / "sol_noctr"
        noctr.mkdir()
        (noctr / "solution.py").write_text((sol / "solution.py").read_text())
        r = subprocess.run([sys.executable, str(HERE / "run_k.py"), str(noctr), str(t), str(t / "out_nc"),
                            "--k", "50", "--alpha", "1.0"], capture_output=True, text=True)
        check("#113 alpha > 0 without item_ctr.json: hard error", r.returncode != 0 and "item_ctr.json" in r.stderr + r.stdout)

        # #112: herding-only null. 'pop' is a consensus item on merged 2-item slates, 'rare' sits on 6-item slates;
        # the user picks uniformly at random. The uncorrected rule says GO, the null-adjusted rule must not fire.
        def pooled(appeal):
            rows, r2 = [], np.random.default_rng(7)
            for i in range(n):
                if i % 2 == 0:
                    shown = ["pop", f"a{i % 13}"]
                else:
                    shown = ["rare"] + [f"b{(i + j) % 17}" for j in range(5)]
                w = np.ones(len(shown))
                if i % 2 == 0:
                    w[0] *= appeal                               # appeal > 1: 'pop' really is better; 'rare' is not
                pick = shown[r2.choice(len(shown), p=w / w.sum())]
                for it in shown:
                    rows.append((f"q{i}", f"u{i % 200}", 10_000 + i, it, int(it == pick)))
            f = t / f"pooled_{appeal}.csv"
            pd.DataFrame(rows, columns=["event_id", "user_id", "timestamp", "itemID", "clicked"]).to_csv(f, index=False)
            return f

        Pp = {"k10": preds("pk10", "pop"), "k50": preds("pk50", "rare")}
        nul = decide_k.decide(t, pooled(1.0), Pp)["diffs_vs_base"]["k10"]
        check("#112 null: uncorrected rule fires (the bias is real)", nul["eligible_uncorrected"] and nul["diff"] > 0.2)
        check("#112 null: null diff ~ the real diff (1/2 - 1/6)", abs(nul["null_diff"] - (1 / 2 - 1 / 6)) < 1e-4)
        check("#112 null: adjusted rule does not fire", not nul["eligible"] and abs(nul["adj_z"]) < 2)
        app = decide_k.decide(t, pooled(4.0), Pp)
        check("#112 real appeal: adjusted rule fires", app["diffs_vs_base"]["k10"]["eligible"] and app["decision"] == "k10")
        check("#112 size-adjusted share reported", "V_size_adjusted" in app["policies"]["k10"]
              and app["diffs_vs_base"]["k10"]["size_adjusted_diff"] > 0)
    print(f"{PASSED}/{PASSED} passed")


if __name__ == "__main__":
    main()
