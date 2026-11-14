#!/usr/bin/env python3
"""#72 step 2: score simple policies (and lane A, if its predictions are given) on the held-out clicks.

  python tanmai/baselines.py /tmp/ho                       # simple policies only (numpy, no LightGBM)
  python tanmai/baselines.py /tmp/ho --preds laneA=/tmp/ho/laneA.csv   # + lane A from nihal/dump_preds.py

Metric (offline proxy of the official rule): for each held-out event where the user clicked, a policy scores 1 if
its ONE item is the clicked item, else 0. Two policies picking the same item both score: full credit, as at scoring.
Reported overall and by history length (the user's clicks in the train part: 0, 1-5, 6-20, 21+).
SE: bootstrap over USERS (a user's rows move together), 400 reps. "diff" is paired against --ref (default laneA if
given, else popular), with its own bootstrap SE: |diff| < 2 SE = noise (team rule).
"""
import argparse
import collections
import csv
import json
import os

import numpy as np

BUCKETS = [("0", 0, 0), ("1-5", 1, 5), ("6-20", 6, 20), ("21+", 21, 10 ** 9)]


def bucket(n):
    return next(name for name, lo, hi in BUCKETS if lo <= n <= hi)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ho_dir", help="output folder of make_holdout.py")
    ap.add_argument("--preds", action="append", default=[], help="name=path.csv (rowid,itemID), repeatable")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--pop-hours", type=float, default=24.0, help="popularity window before the cut")
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the table as markdown here too")
    a = ap.parse_args(argv)

    # 1. the train feedback: each user's clicks in time order
    train = [json.loads(l) for l in open(os.path.join(a.ho_dir, "data", "feedback.jsonl"), encoding="utf-8")]
    train.sort(key=lambda e: e["timestamp"])
    clicks = collections.defaultdict(list)
    for e in train:
        if e.get("clicked_item"):
            clicks[e["user_id"]].append(e["clicked_item"])
    t_cut = max(e["timestamp"] for e in train)

    # 2. popularity: most clicked in the last --pop-hours of train (ties broken by all-train clicks)
    recent_cnt = collections.Counter(e["clicked_item"] for e in train
                                     if e.get("clicked_item") and e["timestamp"] >= t_cut - a.pop_hours * 3600)
    all_cnt = collections.Counter(e["clicked_item"] for e in train if e.get("clicked_item"))
    popular = max(all_cnt, key=lambda i: (recent_cnt[i], all_cnt[i]))

    # 3. the exam: held-out rows and their answers
    rows = list(csv.DictReader(open(os.path.join(a.ho_dir, "labels.csv"), encoding="utf-8", newline="")))

    # 4. the simple policies (each falls back to `popular` for users with no clicks)
    def most_recent(h):
        return h[-1] if h else popular

    def recent3(h):          # most-clicked of the last 3, ties -> the most recent
        last = h[-3:]
        if not last:
            return popular
        c = collections.Counter(last)
        return max(reversed(last), key=lambda i: c[i])

    def repeat_top(h):       # the user's most-clicked item overall, ties -> the most recent
        if not h:
            return popular
        c = collections.Counter(h)
        pos = {i: k for k, i in enumerate(h)}
        return max(c, key=lambda i: (c[i], pos[i]))

    picks = {"popular": {}, "most_recent": {}, "recent3": {}, "repeat_top": {}}
    for r in rows:
        h = clicks.get(r["user_id"], [])
        picks["popular"][r["rowid"]] = popular
        picks["most_recent"][r["rowid"]] = most_recent(h)
        picks["recent3"][r["rowid"]] = recent3(h)
        picks["repeat_top"][r["rowid"]] = repeat_top(h)

    # 5. external predictions (lane A from dump_preds.py), plus the hybrid "recent click if any, else lane A"
    for spec in a.preds:
        name, path = spec.split("=", 1)
        p = {r["rowid"]: r["itemID"] for r in csv.DictReader(open(path, encoding="utf-8", newline=""))}
        missing = sum(1 for r in rows if r["rowid"] not in p)
        if missing:
            print(f"!! {name}: {missing} rows missing (scored 0)")
        picks[name] = p
        picks[f"recent_else_{name}"] = {r["rowid"]: (clicks[r["user_id"]][-1] if clicks.get(r["user_id"])
                                                     else p.get(r["rowid"])) for r in rows}
    ref = a.ref or ("laneA" if "laneA" in picks else "popular")

    # 6. hit matrix: hits[policy][row] = 1 if the pick is the clicked item
    names = list(picks)
    hits = {n: np.array([picks[n].get(r["rowid"]) == r["clicked_item"] for r in rows], float) for n in names}
    users = np.array([r["user_id"] for r in rows])
    bk = np.array([bucket(len(clicks.get(u, []))) for u in users])
    # how often is the held-out click something the user already clicked? (repeat behaviour)
    seen = np.array([r["clicked_item"] in set(clicks.get(r["user_id"], [])) for r in rows], float)

    # 7. bootstrap over users: resample users with replacement, recompute every mean
    uniq, uidx = np.unique(users, return_inverse=True)
    rng = np.random.default_rng(a.seed)
    groups = [("all", np.ones(len(rows), bool))] + [(b, bk == b) for b, _, _ in BUCKETS]
    groups = [(g, m) for g, m in groups if m.sum() > 0]
    W = rng.poisson(1.0, size=(a.reps, len(uniq)))[:, uidx]          # Poisson bootstrap weights per user

    def mean_se(x, m):
        w = W[:, m]
        num = (w * x[m]).sum(1)
        den = np.maximum(w.sum(1), 1)
        return x[m].mean(), (num / den).std()

    lines = [f"holdout rows {len(rows)} (users {len(uniq)}), popular item {popular}, ref = {ref}", "",
             "| policy | " + " | ".join(f"{g} (n={int(m.sum())})" for g, m in groups) + " |",
             "|---|" + "---|" * len(groups)]
    for n in names:
        cells = []
        for g, m in groups:
            mu, se = mean_se(hits[n], m)
            cell = f"{mu:.4f} ± {se:.4f}"
            if n != ref:
                d, dse = mean_se(hits[n] - hits[ref], m)
                flag = " **" if abs(d) >= 2 * dse and dse > 0 else ""
                cell += f" (Δ {d:+.4f} ± {dse:.4f}{flag})"
            cells.append(cell)
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines += ["", "| held-out click was already in the user's train clicks | " +
              " | ".join(f"{seen[m].mean():.3f}" for g, m in groups) + " |",
              "", "Δ = paired difference vs ref; ** = |Δ| ≥ 2 SE (not noise). Bootstrap over users."]
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt + "\n")


if __name__ == "__main__":
    main()
