#!/usr/bin/env python3
"""Do off-consensus picks pay? One unbiased reading from a finished round. See anish/PREREG_offslate.md.

  python anish/offslate_truth.py ROUND_INPUT_DIR LABELS.csv[.gz] OURS.csv [--boot 1000]

ROUND_INPUT_DIR  that round's input (x_pred.csv, catalog.csv, feedback.jsonl or .jsonl.gz): the history we had.
LABELS           the released long file event_id,user_id,timestamp,itemID,clicked (cut to the round's window here).
OURS             rowid,itemID: what our submitted zip offered (always on the pooled slate, because we put it there).

For every clicked slate it compares our pick with the mode-2 pick (the user's most-clicked valid past click, tie: most
recent). Where the two differ, OUR win rate is exact; mode 2's is read on the slates that hold its item (rivals put it
there). If our different picks win more, head-to-head results can be trusted and the lower bound is too harsh; if they
win less, the lower bound is right and we should offer exactly what mode 2 offers. Laptop only; reads files, writes
nothing."""
import argparse
import collections
import gzip
import json
import os

import numpy as np
import pandas as pd


def read_feedback(d):
    for name in ("feedback.jsonl", "feedback.jsonl.gz"):
        p = os.path.join(d, name)
        if os.path.exists(p):
            op = gzip.open if p.endswith(".gz") else open
            with op(p, "rt") as fh:
                return [json.loads(ln) for ln in fh if ln.strip()]
    raise SystemExit(f"no feedback.jsonl(.gz) in {d}")


def boot(d, users, B, seed=0):
    d = np.asarray(d, float)
    if len(d) == 0:
        return float("nan"), float("nan")
    u, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=d, minlength=len(u))
    c = np.bincount(inv, minlength=len(u)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    return d.mean(), (s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)).std(ddof=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir"); ap.add_argument("labels"); ap.add_argument("ours")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    x = pd.read_csv(os.path.join(a.input_dir, "x_pred.csv"), dtype=str)
    x["t"] = x.timestamp.astype(int)
    cat = pd.read_csv(os.path.join(a.input_dir, "catalog.csv"), dtype={"itemID": str})
    vf, vt = dict(zip(cat.itemID, cat.valid_from)), dict(zip(cat.itemID, cat.valid_to))
    w0 = int(x.t.min())
    cnt, last, seen = collections.defaultdict(collections.Counter), collections.defaultdict(dict), set()
    for r in sorted(read_feedback(a.input_dir), key=lambda r: r["timestamp"]):
        if r["timestamp"] >= w0:
            continue
        u = str(r["user_id"]); seen.add(u)
        c = r.get("clicked_item")
        if c is not None:
            cnt[u][str(c)] += 1; last[u][str(c)] = r["timestamp"]
    lab = pd.read_csv(a.labels, dtype={"event_id": str, "user_id": str, "itemID": str})
    lab = lab[lab.timestamp >= w0]
    g = lab.groupby("event_id", sort=False)
    ev = g.agg(user_id=("user_id", "first"), t=("timestamp", "first")).reset_index()
    ev["slate"] = g.itemID.apply(set).values
    ev["win"] = ev.event_id.map(lab[lab.clicked == 1].drop_duplicates("event_id").set_index("event_id").itemID)
    m = x.merge(ev, on=["user_id", "t"], how="inner").drop_duplicates("rowid")
    m["ours"] = m.rowid.map(pd.read_csv(a.ours, dtype=str).set_index("rowid").itemID)
    m = m[m.win.notna() & m.ours.notna()]

    def mode2(u, t):
        c = cnt.get(u)
        pc = [i for i in c if i in vf and vf[i] <= t < vt[i]] if c else []
        return max(pc, key=lambda i: (c[i], last[u][i])) if pc else None
    m["m2"] = [mode2(u, t) for u, t in zip(m.user_id, m.t)]
    m["kind"] = np.where(~m.user_id.isin(seen), "cold", np.where(m.m2.isna(), "seen, no valid past click", "warm"))
    m["ow"] = (m.ours == m.win).astype(float)
    m["our_on"] = [o in s for o, s in zip(m.ours, m.slate)]
    print(f"clicked slates matched: {len(m):,}; our pick on the slate {m.our_on.mean():.2%} (must be ~100 %)")
    sc, se = boot(m.ow, m.user_id.values, a.boot)
    print(f"replay score, all rows: {100 * sc:.2f} +- {100 * se:.2f}")
    for k, d in m.groupby("kind"):
        sc, se = boot(d.ow, d.user_id.values, a.boot)
        print(f"  {k:26s} n {len(d):6,}  score {100 * sc:.2f} +- {100 * se:.2f}")
    w = m[m.kind == "warm"].copy()
    w["m2w"] = (w.m2 == w.win).astype(float)
    w["m2_on"] = [i in s for i, s in zip(w.m2, w.slate)]
    same, dif = w[w.ours == w.m2], w[w.ours != w.m2]
    print(f"warm rows: our pick = mode 2 on {len(same) / max(len(w), 1):.1%}; differs on {len(dif):,}")
    sc, se = boot(same.ow, same.user_id.values, a.boot)
    print(f"  same pick:    score {100 * sc:.2f} +- {100 * se:.2f}  (n {len(same):,})")
    if len(dif):
        sc, se = boot(dif.ow, dif.user_id.values, a.boot)
        print(f"  differ, OURS: wins {100 * sc:.2f} +- {100 * se:.2f}  (exact: our item is on every one of these slates)")
        lb, _ = boot(dif.m2w, dif.user_id.values, a.boot)
        print(f"  differ, mode 2: on the slate {dif.m2_on.mean():.1%}; lower bound {100 * lb:.2f}")
        on = dif[dif.m2_on]
        d, se = boot(on.ow - on.m2w, on.user_id.values, a.boot)
        print(f"  PRE-REGISTERED: rows where mode 2's item is also on the slate (n {len(on):,}): ours {100 * on.ow.mean():.2f} "
              f"vs mode 2 {100 * on.m2w.mean():.2f}, diff {100 * d:+.2f} +- {100 * se:.2f} (z {d / se if se else float('nan'):+.1f})")
        off = dif[~dif.m2_on]
        print(f"  rows where mode 2's item is NOT on the slate (n {len(off):,}): ours wins {100 * off.ow.mean() if len(off) else float('nan'):.2f}")
    c = m[m.kind == "cold"]
    if len(c):
        rows = []
        for it, n in collections.Counter(i for s in c.slate for i in s).most_common(40):
            if n >= 100:
                hit = [it in s for s in c.slate]
                rows.append((it[-8:], n, round(float((c.win[hit] == it).mean()), 3), it in vt and int(vt[it])))
        print("cold rows, items on >= 100 clicked slates (item, slates, win rate when on the slate, valid_to):")
        for r in sorted(rows, key=lambda r: -r[2])[:8]:
            print("   ", r)


if __name__ == "__main__":
    main()
