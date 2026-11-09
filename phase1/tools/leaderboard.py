#!/usr/bin/env python3
"""Semi-live leaderboard: fetch the portal's phase-1 leaderboard and write leaderboard/live.md + history.csv.

  python tools/leaderboard.py --out DIR                 # fetch with the header in ~/.lb_auth (one line, e.g.
                                                        #   "Cookie: session=..." or "Authorization: Bearer ...")
  python tools/leaderboard.py --out DIR --file lb.json  # parse a saved response instead (for testing)
Exit code 0 always; prints CHANGED or UNCHANGED. The auth header is read from ~/.lb_auth (or $LB_AUTH) and never
written anywhere. Standard library only.
"""
import argparse
import csv
import datetime as dt
import json
import os
import sys
import urllib.request

URL = "https://portal-techarena-ireland.hackathon.com/api/leaderboard?phase=1&round=1"
US = "Learn2RecSmartly"
CUT = 15

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--file"); ap.add_argument("--url", default=URL)
a = ap.parse_args()


def fetch():
    hdr = os.environ.get("LB_AUTH") or open(os.path.expanduser("~/.lb_auth")).read().strip()
    k, v = hdr.split(":", 1)
    req = urllib.request.Request(a.url, headers={k.strip(): v.strip(), "Accept": "*/*", "x-requested-with": "api",
                                                 "User-Agent": "Mozilla/5.0"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def rows_of(obj):
    """The portal format: {"results": [{"name", "auc", ...}]}; else find a list of entries and guess the keys."""
    if isinstance(obj, dict) and isinstance(obj.get("results"), list):
        return sorted(((str(d["name"]).strip(), round(float(d["auc"]), 6)) for d in obj["results"]
                       if d.get("name") is not None and d.get("auc") is not None), key=lambda x: -x[1])
    cands = []
    def walk(o):
        if isinstance(o, list) and o and all(isinstance(x, dict) for x in o):
            cands.append(o)
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(obj)
    if not cands:
        sys.exit("no list of entries found in the response; save it with --file and check its shape")
    lst = max(cands, key=len)
    def pick(d, keys, num):
        for k in d:
            if any(s in k.lower() for s in keys):
                v = d[k]
                if isinstance(v, dict):
                    v = pick(v, keys, num) if num else (v.get("name") or v.get("title"))
                if v is None:
                    continue
                if num:
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        continue
                return str(v)
        return None
    out = []
    for d in lst:
        team = pick(d, ("team", "name", "title"), False)
        score = pick(d, ("score", "auc", "public", "value", "best"), True)
        if team is not None and score is not None:
            out.append((team.strip(), round(score, 6)))
    return sorted(out, key=lambda x: -x[1])


data = json.load(open(a.file)) if a.file else fetch()
rows = rows_of(data)
os.makedirs(a.out, exist_ok=True)
now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
prev = {}
hist = os.path.join(a.out, "history.csv")
if os.path.exists(hist):
    for r in csv.DictReader(open(hist, encoding="utf-8")):
        prev[r["team"]] = float(r["score"])                       # last seen score per team
changed = [t for t, s in rows if prev.get(t) != s]
if changed or not os.path.exists(hist):
    new = not os.path.exists(hist)
    with open(hist, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "team", "score"])
        for t, s in rows:
            if prev.get(t) != s:
                w.writerow([now, t, f"{s:.6f}"])
cut = rows[CUT - 1][1] if len(rows) >= CUT else None
ours = next(((i + 1, s) for i, (t, s) in enumerate(rows) if t == US), None)
L = [f"# Phase 1 leaderboard (semi-live)", "", f"Fetched {now}. {len(rows)} teams. Changes since the previous fetch are marked.", ""]
if ours and cut:
    gap = ours[1] - cut
    L.append(f"**{US}: #{ours[0]} at {ours[1]:.6f}.** #{CUT} is {cut:.6f}, so we are "
             f"{'above' if gap >= 0 else 'below'} the line by {abs(gap):.6f}.")
    L.append("")
L += ["| # | Team | Score | Change |", "|---|---|---|---|"]
for i, (t, s) in enumerate(rows):
    d = s - prev[t] if t in prev and prev[t] != s else None
    ch = f"+{d:.6f}" if d and d > 0 else (f"{d:.6f}" if d else ("new" if t not in prev and prev else ""))
    name = f"**{t}**" if t == US else t
    L.append(f"| {i + 1}{' ✂' if i + 1 == CUT else ''} | {name} | {s:.6f} | {ch} |")
open(os.path.join(a.out, "live.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("CHANGED" if changed else "UNCHANGED", f"({len(changed)} teams moved)")
