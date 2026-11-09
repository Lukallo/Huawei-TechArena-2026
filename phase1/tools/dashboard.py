#!/usr/bin/env python3
"""Local live dashboard for the boxes and agents: http://localhost:8765 (refreshes itself every 60 s, filters survive).

  python tools/dashboard.py [--port 8765]

Every 60 s it runs `git fetch` and reads, without touching the working tree:
  origin/claude-dev: box/MESSAGES.md (who said what, when), box/QUEUE.md (J-jobs), box/gate_log.tsv, box/RESEARCH_BACKLOG.md
  origin/main:       agent-exchange/BOX_JOBS.md (team inbox), leaderboard/live.md + history.csv
and every 5 min the `box-candidates` release, every minute the `box-status` beacons (via gh). Standard library only.
Routes: /  (full page), /body (page body, used by the in-page refresh), /fetch?name=, POST /record.
"""
import argparse
import csv
import datetime as dt
import html
import io
import json
import os
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GH = os.path.expanduser("~/tools/gh/bin/gh.exe")
REPO = "Lukallo/Huawei-TechArena-2026"
AGENTS = ["laptop", "box1", "box2", "box3", "box4", "box5", "box6", "magpie", "wolf", "lee", "vincent", "butch", "jules", "hattori", "oldboy"]
DISPLAY = {"laptop": "Marsellus · coordinator (cloud)", "box6": "osprey · researcher (box6)", "box3": "box3 · researcher",
           "magpie": "magpie · discovery (laptop)", "box1": "box1 · executor", "box2": "box2 · combo builder",
           "box4": "box4 · executor", "box5": "box5 · executor", "wolf": "wolf · cloud loop", "lee": "lee · intel / mechanisms",
           "vincent": "vincent · interaction re-derivation", "butch": "butch · private-score lane",
           "jules": "jules · posterior-predictive offsets",
           "hattori": "hattori · new agent (lane tbd)", "oldboy": "oldboy · new agent (lane tbd)"}
SHORT = {"laptop": "Marsellus", "box6": "osprey"}
short = lambda a: SHORT.get(a, a)
DEADLINES = [("freeze", "2026-11-04 17:59"), ("final checks", "2026-11-04 20:59"), ("ship by", "2026-11-04 22:59"),
             ("phase 1 closes", "2026-11-04 23:59")]
SILENT_MIN = 30
STATE = {"updated": None, "error": "", "cands": [], "cands_at": 0, "load": {}, "load_at": 0}
LOCK = threading.Lock()
NOWIN = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}   # git / gh children never open a console window
e = html.escape


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, **NOWIN, encoding="utf-8", errors="replace").stdout


def show(ref, path):
    return git("show", f"{ref}:{path}")


def norm_sender(s):
    s = s.strip().lower()
    for alias, a in (("osprey", "box6"), ("marsellus", "laptop")):
        if s.startswith(alias):
            return a
    for a in AGENTS:
        if s.startswith(a):
            return a
    return s.split()[0] if s else "?"


def parse_messages(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d) UTC \| (.+?) (?:→|->) (.+?) \| (.*)$", line)
        if m:
            t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
            out.append({"t": t, "from": norm_sender(m.group(2)), "from_raw": m.group(2).strip(), "to": m.group(3).strip(), "msg": m.group(4)})
    return out


def parse_jobs(text, pat):
    """Job headings plus a timestamp: the job's 'posted: YYYY-MM-DD HH:MM' line, else a 'claimed ...' time in the status."""
    jobs = []
    for line in text.splitlines():
        m = re.match(pat, line)
        if m:
            jobs.append({"id": m.group(1), "status": m.group(2), "title": m.group(3).strip(), "when": ""})
            c = re.search(r"claimed\s+(\d+ \w+ )?(\d\d:\d\d)", m.group(2))
            if c:
                jobs[-1]["when"] = f"claimed {(c.group(1) or '').strip()} {c.group(2)}".replace("  ", " ")
        elif jobs and not jobs[-1]["when"]:
            p = re.search(r"posted:\s*(\d{4}-\d\d-\d\d \d\d:\d\d)", line)
            if p:
                jobs[-1]["when"] = p.group(1)[5:]
    return jobs


# ---------- research backlog ----------
NAMES = ["box1", "box2", "box3", "box4", "box5", "box6", "osprey", "magpie", "marsellus", "laptop", "wolf", "lee",
         "vincent", "butch", "jules", "hattori", "oldboy"]
RSTAT = [("running", r"running"), ("dead", r"dead|absorbed|no gain|sub-bar|folded|moved to|fail"),
         ("done", r"pass|done|built|kept|small pass|cols done|confirmed"), ("next", r"queued|next|low|open")]


def who(text):
    out = []
    for n in NAMES:
        if re.search(rf"\b{n}\b", text.lower()):
            a = {"box6": "osprey", "marsellus": "Marsellus"}.get(n, n)
            if a not in out:
                out.append(a)
    return out


def rstatus(tag):
    s = tag.strip().lower()
    if s.startswith("="):
        return "dead"
    for k, p in RSTAT:
        if re.match(rf"(?:{p})\b", s):
            return k
    return None


def parse_research(text):
    """One row per backlog line that starts an R/L item. Status = the LAST bracket tag with a known verdict word."""
    items, sec, sub = [], "", ""
    for ln, l in enumerate(text.splitlines(), 1):
        if l.startswith("## "):
            sec, sub = l[3:].split("(")[0].strip(), ""
            continue
        s = l.strip()
        if s.startswith("**") and not re.match(r"\*\*(R|L)\d", s):
            sub = re.sub(r"\*\*|\(.*", "", s).strip(" :")[:40]
            continue
        m = re.match(r"^\s*(?:-|\d+\.)\s+\**((?:R|L)\d+[a-z0-9]*)\b(.*)$", l)
        if not m:
            continue
        rid, rest = m.group(1), m.group(2)
        tags = list(re.finditer(r"\[([^\[\]]{3,})\]", rest))
        known = [(t, rstatus(t.group(1))) for t in tags if rstatus(t.group(1))]
        dead_sec = sec.lower().startswith("dead")
        if known:
            tag, st = known[-1]
        elif tags:
            tag, st = tags[0], ("dead" if dead_sec else "reported")
        else:
            tag, st = None, ("dead" if dead_sec else "next")
        tt = tag.group(1) if tag else ""
        title = re.sub(r"\*\*", "", rest[:tags[0].start()] if tags else rest).strip(" :*-")
        after = ""
        if tags:                                           # text after the first tag, minus the chosen status tag itself
            tail = rest[tags[0].end():] if tag is not tags[0] else rest[tag.end():]
            after = re.sub(r"\*\*|\s+", " ", tail.replace(f"[{tag.group(1)}]", "") if tag else tail).strip(" :*→-.")
        tm = re.search(r"\b(\d{1,2}:(?:\d\d|\dx))\b", tt)
        dm = re.match(r"^[^:]*?(?:\d{1,2}:[\dx]{2})?\s*:\s*(.*)$", tt, re.S)
        detail = dm.group(1).strip() if dm else ""
        if re.match(r"^[\dx]{2}(\b|$)", detail):
            detail = detail[2:].lstrip(": ")
        if not re.sub(r"(?i)\b(" + "|".join(NAMES) + r")\b|[\s+/,&]|and", "", detail):
            detail = ""                                    # detail was only the owner list
        items.append(dict(id=rid, line=ln, sec=sec, sub=sub, status=st, owners=who(tt) or who(title),
                          when=tm.group(1) if tm else "", title=title, detail=detail, after=after))
    by = {}
    for it in items:
        by.setdefault(it["id"], []).append(it)
    for it in items:
        others = [o for o in by[it["id"]] if o is not it]
        it["conflict"] = it["status"] == "running" and any(o["status"] in ("dead", "done") for o in others)
        it["also"] = ", ".join(f"L{o['line']} {o['status']}" for o in others)
    return items


CLAIM_ST = r"\b(CLAIMED|KEPT|DEAD|PASS|DONE|RUNNING|ABANDONED|RELEASED|NULL)\b"


def parse_claims(text):
    """docs/LOOP_CLAIMS.md lines in either form: 'YYYY-MM-DD HH:MM | who | idea | STATUS ...' or
    '- YYYY-MM-DD HH:MM UTC who Rnnn STATUS ...'."""
    out = []
    for l in text.splitlines():
        m = re.match(r"^\s*-?\s*(\d{4}-\d\d-\d\d \d\d:\d\d)\s*(?:UTC)?\s*(.*)$", l)
        if not m:
            continue
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc); rest = m.group(2).strip(" |")
        if "|" in rest:
            parts = [p.strip() for p in rest.split("|")]
            who_, text = parts[0], " | ".join(parts[1:])
        else:
            who_, _, text = rest.partition(" ")
        st = re.search(CLAIM_ST, text)
        out.append({"t": t, "who": who_.replace("loop-", ""), "status": st.group(1).lower() if st else "note", "text": text})
    return out


def parse_results(text):
    """box/RESULTS.md: the '- **...' result bullets with the '## ' heading they sit under (file order = oldest first)."""
    out, head = [], ""
    for ln, l in enumerate(text.splitlines(), 1):
        if l.startswith("## "):
            head = l[3:].strip()
        elif l.startswith("- **"):
            s = l.lower()[:200]                            # verdict = the earliest verdict word near the start
            hits = [(m.start(), k) for k, p in (("dead", r"\bdead\b|\bnull\b|no effect|no gain|rejected|\bfail"),
                                                ("done", r"\bkept\b|\bpass\b|\bwins\b|confirmed|\bkeep\b"))
                    for m in [re.search(p, s)] if m]
            st = min(hits)[1] if hits else "reported"
            out.append({"line": ln, "head": head, "text": re.sub(r"\*\*", "", l[2:]), "status": st})
    return out


def file_age(ref, path):
    s = git("log", "-1", "--format=%ct", ref, "--", path).strip()
    return int(s) if s.isdigit() else 0


def refresh():
    git("fetch", "-q", "--no-write-fetch-head", "origin")
    msgs = parse_messages(show("origin/claude-dev", "box/MESSAGES.md"))
    queue = parse_jobs(show("origin/claude-dev", "box/QUEUE.md"), r"^## (J\d+[a-z]?) \[([^\]]*)\]\s*(.*)$")
    inbox = parse_jobs(show("origin/main", "agent-exchange/BOX_JOBS.md"), r"^## (JOB-[\w-]+) \[([^\]]*)\]\s*(.*)$")
    gl = list(csv.reader(io.StringIO(show("origin/claude-dev", "box/gate_log.tsv")), delimiter="\t"))
    gates = [("gate", r[0], r[1], r[3], r[4], r[6]) for r in gl[1:] if len(r) >= 7 and not r[0].startswith(("<", "=", ">"))]
    pl = list(csv.reader(io.StringIO(show("origin/claude-dev", "box/pretest_log.tsv")), delimiter="\t"))
    gates += [("pretest", r[0], r[1], r[4], r[5], r[7]) for r in pl if len(r) >= 8 and re.match(r"\d\d-\d\d \d\d:\d\d", r[0])]
    gates = sorted(gates, key=lambda g: g[1])[-25:]
    claims = parse_claims(show("origin/main", "docs/LOOP_CLAIMS.md"))
    results = parse_results(show("origin/claude-dev", "box/RESULTS.md"))
    ages = {k: file_age(ref, p) for k, ref, p in (("queue", "origin/claude-dev", "box/QUEUE.md"), ("inbox", "origin/main", "agent-exchange/BOX_JOBS.md"),
                                                 ("gates", "origin/claude-dev", "box/pretest_log.tsv"), ("gates2", "origin/claude-dev", "box/gate_log.tsv"),
                                                 ("claims", "origin/main", "docs/LOOP_CLAIMS.md"), ("results", "origin/claude-dev", "box/RESULTS.md"))}
    live = show("origin/main", "leaderboard/live.md")
    research = parse_research(show("origin/claude-dev", "box/RESEARCH_BACKLOG.md"))
    rb_age = git("log", "-1", "--format=%ct", "origin/claude-dev", "--", "box/RESEARCH_BACKLOG.md").strip()
    try:
        lbtail = open(os.path.join(ROOT, "box", "logs", "leaderboard.out"), encoding="utf-8", errors="replace").read().splitlines()[-1]
    except Exception:
        lbtail = ""
    hist = list(csv.DictReader(io.StringIO(show("origin/main", "leaderboard/history.csv"))))
    ours = [(h["time"], h["score"]) for h in hist if h.get("team") == "Learn2RecSmartly"]
    if time.time() - STATE["cands_at"] > 300 and os.path.exists(GH):
        r = subprocess.run([GH, "release", "view", "box-candidates", "--repo", REPO, "--json", "assets"],
                           capture_output=True, text=True, **NOWIN)
        try:
            a = json.loads(r.stdout)["assets"]
            STATE["cands"] = sorted(((x["name"], x["updatedAt"]) for x in a if x["name"].endswith(".csv")), key=lambda x: x[1], reverse=True)
            STATE["cands_at"] = time.time()
        except Exception:
            pass
    if time.time() - STATE["load_at"] > 50 and os.path.exists(GH):
        d = os.path.join(ROOT, "box", "logs", "status_dl"); os.makedirs(d, exist_ok=True)
        subprocess.run([GH, "release", "download", "box-status", "--repo", REPO, "--pattern", "*.json", "--dir", d, "--clobber"],
                       capture_output=True, text=True, **NOWIN)
        load = {}
        for fn in os.listdir(d):
            try:
                j = json.load(open(os.path.join(d, fn)))
                if "load5" in j:   # skip non-load beacons such as box6_poll.json (same "box" key, other schema)
                    load[j["box"]] = j
            except Exception:
                pass
        STATE["load"] = load; STATE["load_at"] = time.time()
    with LOCK:
        STATE.update(msgs=msgs, queue=queue, inbox=inbox, gates=gates, claims=claims, results=results, ages=ages, live=live, ours=ours, research=research, lbtail=lbtail,
                     rb_at=int(rb_age) if rb_age.isdigit() else 0, updated=dt.datetime.now(dt.timezone.utc), error="")


SCORES = os.path.join(ROOT, "box", "board_scores.tsv")


def read_scores():
    try:
        return {r["name"]: r for r in csv.DictReader(open(SCORES, encoding="utf-8"), delimiter="	")}
    except Exception:
        return {}


def write_score(name, score):
    rows = read_scores()
    rows[name] = {"name": name, "board": f"{float(score):.6f}", "recorded_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M"),
                  "note": rows.get(name, {}).get("note", "")}
    with open(SCORES, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["name", "board", "recorded_utc", "note"], delimiter="	"); w.writeheader()
        for r in sorted(rows.values(), key=lambda r: r["recorded_utc"]):
            w.writerow({k: r.get(k, "") for k in ["name", "board", "recorded_utc", "note"]})


def loop():
    while True:
        try:
            refresh()
        except Exception as ex:
            with LOCK:
                STATE["error"] = repr(ex)
        time.sleep(60)


# ---------- rendering helpers ----------
def mins(t, now):
    return max(0, int((now - t).total_seconds() // 60))


def hm(m):
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def age_cls(m):
    return "ok" if m < SILENT_MIN else ("warn" if m < 120 else "bad")


def pill(kind, text=None):
    return f"<span class='pill p-{kind}'>{e(text or kind.upper())}</span>"


def fbar(tid, chips=(), owners=(), ph="filter…"):
    """Filter bar for table #tid: free text + one-of chips (row data-s) + agent select (row data-o). Client-side, see JS."""
    c = "".join(f"<button type=button class=chip data-v='{e(v)}'>{e(lbl)} <b>{n}</b></button>" for v, lbl, n in chips)
    o = ("<select aria-label='agent'><option value=''>all agents</option>" + "".join(f"<option>{e(x)}</option>" for x in owners)
         + "</select>") if owners else ""
    return f"<div class=fbar data-ft='{tid}'><input type=search placeholder='{e(ph)}' aria-label='filter'>{c}{o}<span class='cnt muted'></span></div>"


def table(tid, head, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in head)
    return f"<div class=tw><table id={tid} class='{cls}'><thead><tr>{th}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"


def longtext(t, n=240):
    return e(t) if len(t) <= n else f"<details><summary>{e(t[:n])}… <span class=more>more</span></summary>{e(t[n:])}</details>"


def safe(name, fn, *a):
    try:
        return fn(*a)
    except Exception as ex:
        return f"<section><h2>{e(name)}</h2><p class=errbox>could not render: {e(repr(ex))}</p></section>"


def board_info(live):
    lines = live.splitlines()
    rows = [[c.strip().replace("**", "") for c in l.strip().strip("|").split("|")]
            for l in lines if l.startswith("| ") and not l.startswith("| #") and not l.startswith("|---")]
    fetched = re.search(r"Fetched (\d{4}-\d\d-\d\d \d\d:\d\d) UTC", live)
    ri = next((i for i, r in enumerate(rows) if len(r) > 1 and r[1] == "Learn2RecSmartly"), None)
    def num(x):
        try:
            return float(x)
        except Exception:
            return None
    info = {"rows": rows, "ri": ri, "teams": len(rows),
            "fetched": dt.datetime.strptime(fetched.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc) if fetched else None}
    if ri is not None:
        info["rank"] = int(re.match(r"\d+", rows[ri][0]).group(0)); info["score"] = num(rows[ri][2])
        if ri > 0:
            info["above"] = (rows[ri - 1][1], num(rows[ri - 1][2]))
        if ri + 1 < len(rows):
            info["below"] = (rows[ri + 1][1], num(rows[ri + 1][2]))
        cut = next((r for r in rows if "✂" in r[0]), None)
        info["cut"] = num(cut[2]) if cut else None
    return info


def sec_kpis(S, now, B):
    k = []
    if B.get("rank"):
        k.append(("rank", f"#{B['rank']}", f"of {B['teams']} · top 15 advance", "ok" if B["rank"] <= 15 else "bad"))
        k.append(("public score", f"{B['score']:.6f}", "P5", ""))
        if B.get("above") and B["above"][1] is not None:
            k.append(("to pass #" + str(B["rank"] - 1), f"+{B['above'][1] - B['score']:.6f}", B["above"][0], ""))
        if B.get("below") and B["below"][1] is not None:
            g = B["score"] - B["below"][1]
            k.append(("lead over #" + str(B["rank"] + 1), f"{g:.6f}", B["below"][0], "warn" if g < 0.00005 else ""))
    if B.get("fetched"):
        m = mins(B["fetched"], now); k.append(("board fetched", hm(m) + " ago", "updater every 15 min", age_cls(m // 2)))
    nxt = [(n, dt.datetime.strptime(t, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)) for n, t in DEADLINES]
    up = [(n, t) for n, t in nxt if t > now]
    if up:
        n, t = up[0]; m = int((t - now).total_seconds() // 60)
        k.append((n + " in", hm(m), f"{t:%H:%M} UTC · then " + ", ".join(f"{x} {y:%H:%M}" for x, y in up[1:]), "warn" if m < 120 else ""))
    msgs = S["msgs"]
    silent = [short(a) for a in AGENTS if (lambda mm: not mm or mins(mm[-1]["t"], now) > SILENT_MIN)([m for m in msgs if m["from"] == a])]
    k.append(("silent > 30 min", str(len(silent)), ", ".join(silent) or "everyone posting", "warn" if silent else "ok"))
    R = S.get("research", [])
    k.append(("research running", str(sum(r["status"] == "running" for r in R)),
              f"{sum(r['conflict'] for r in R)} stale/conflicting tags", "warn" if any(r["conflict"] for r in R) else ""))
    tiles = "".join(f"<div class='kpi {c}'><small>{e(a)}</small><b>{e(b)}</b><span>{e(d)}</span></div>" for a, b, d, c in k)
    return f"<div class=kpis>{tiles}</div>"


def sec_board(S, now, B):
    rows, ri = B["rows"], B["ri"]
    if ri is None:
        return "<section id=board><h2>Board</h2><p class=muted>no leaderboard data on origin/main</p></section>"
    pick = list(range(min(3, len(rows)))) + list(range(max(3, ri - 4), min(len(rows), ri + 4)))
    out, prev = [], -1
    for i in pick:
        if i != prev + 1:
            out.append("<tr class=gap><td colspan=5>⋯</td></tr>")
        r = rows[i]; s = r[2] if len(r) > 2 else ""
        d = ""
        try:
            d = f"{float(s) - B['score']:+.6f}" if i != ri else "—"
        except Exception:
            pass
        cl = " class=us" if i == ri else (" class=cut" if "✂" in r[0] else "")
        out.append(f"<tr{cl}><td class=num>{e(r[0])}</td><td>{e(r[1])}</td><td class=num>{e(s)}</td><td class=num>{e(d)}</td>"
                   f"<td class=num>{e(r[3] if len(r) > 3 else '')}</td></tr>")
        prev = i
    lbwarn = ("<p class=errbox>Leaderboard tracker: auth expired, refresh ~/.lb_auth</p>"
              if "expired" in S.get("lbtail", "").lower() else "")
    ours = " → ".join(s for _, s in S["ours"][-8:])
    hist = f"<p class=muted>our history: {e(ours)}</p>" if ours else ""
    return (f"<section id=board><h2>Board <span class=muted>(✂ = advancement line)</span></h2>{lbwarn}{hist}"
            + table("t-board", ["#", "team", "score", "vs us", "change"], out, "compact") + "</section>")


def sec_agents(S, now):
    msgs = S["msgs"]; rows = []; ns = na = 0
    extra = []                                             # senders not in AGENTS who posted in the last 12 h show up by themselves
    for m in msgs:
        if m["from"] not in AGENTS and m["from"] not in extra and m["from"] not in ("?", "luka") and (now - m["t"]).total_seconds() < 12 * 3600:
            extra.append(m["from"])
    for a in AGENTS + extra:
        mine = [m for m in msgs if m["from"] == a]
        last = mine[-1] if mine else None
        m = mins(last["t"], now) if last else 10 ** 6
        silent = m > SILENT_MIN
        ns += silent; na += not silent
        nm, _, role = DISPLAY.get(a, f"{a} · new sender (auto-added)").partition(" · ")
        age = (f"<span class='dot {age_cls(m)}'></span>{hm(m)}" if last else "<span class='dot bad'></span>never") + \
              (" " + pill("blocked", "SILENT") if silent else "")
        L = S.get("load", {}).get(a)
        if L:
            sec = int(now.timestamp() - L.get("t", 0)); frac = L.get("load5", 0) / max(L.get("cores", 1), 1)
            memu = 1 - L.get("mem_avail_gb", 0) / max(L.get("mem_total_gb", 1), 1)
            col = "ok" if frac < 0.8 else ("warn" if frac < 1.1 else "bad")
            tops = "".join(f"<li>{t.get('cpu', 0):.0f}% · {t.get('rss_gb', '?')} GB · {e(str(t.get('cmd', ''))[:80])}</li>" for t in L.get("top", [])[:3])
            beacon = (f"<span class='dot {'ok' if sec < 150 else ('warn' if sec < 600 else 'bad')}'></span>{sec}s ago"
                      f"<div class=bar title='load {frac:.0%}'><span class={col} style='width:{min(frac, 1.5) / 1.5 * 100:.0f}%'></span></div>"
                      f"<small>CPU {frac:.0%} of {L.get('cores', '?')} · RAM {memu:.0%} of {L.get('mem_total_gb', 0):.0f} GB · "
                      f"{L.get('disk_free_gb', '?')} GB disk free</small>"
                      + (f"<details><summary class=more>top procs</summary><ul class=top>{tops}</ul></details>" if tops else ""))
        else:
            beacon = "<span class=muted>—</span>"
        running = [r for r in S.get("research", []) if r["status"] == "running" and not r["conflict"] and short(a) in r["owners"]]
        jl = "<br>".join(f"<b>{e(r['id'])}</b> {e(r['title'][:60])}" for r in running) or "<span class=muted>—</span>"
        msg = longtext(last["msg"], 220) if last else ""
        rows.append(f"<tr class='{'silent' if silent else ''}' data-s='{'silent' if silent else 'active'}' data-o='{e(short(a))}'>"
                    f"<td><b>{e(nm)}</b><div class=detail>{e(role)}</div></td><td class=nowrap>{age}</td><td class=beacon>{beacon}</td>"
                    f"<td class=jobs>{jl}</td><td class=msgcol>{msg}</td></tr>")
    return ("<section id=agents><h2>Agents</h2>" + fbar("t-agents", [("active", "active", na), ("silent", f"silent > {SILENT_MIN} min", ns)])
            + table("t-agents", ["agent", "last post", "box beacon", "running (research backlog)", "latest message"], rows) + "</section>")


RORDER = {"running": 0, "next": 1, "reported": 2, "done": 3, "dead": 4}
RPILL = {"running": "running", "next": "open", "reported": "waiting", "done": "done", "dead": "dead"}


def sec_research(S, now):
    R = sorted(S.get("research", []), key=lambda r: (RORDER.get(r["status"], 9), r["line"]))
    rows = []
    for r in R:
        s = r["status"] + (" conflict" if r["conflict"] else "")
        url = f"https://github.com/{REPO}/blob/claude-dev/box/RESEARCH_BACKLOG.md#L{r['line']}"
        flag = (f" {pill('blocked', 'STALE?')}<div class=detail>also listed: {e(r['also'])}</div>" if r["conflict"]
                else (f"<div class=detail>also L: {e(r['also'])}</div>" if r["also"] else ""))
        sub = " · ".join(x for x in (r["sec"], r["sub"]) if x)
        body = f"<b>{e(r['title'][:150])}</b>" + (f"<div class=detail>{e(r['after'][:200])}</div>" if r["after"] else "")
        if r["detail"]:
            body += f"<div class=result>{longtext(r['detail'], 260)}</div>"
        rows.append(f"<tr class=b-{RPILL[r['status']]} data-s='{s}' data-o='{e(' '.join(r['owners']))}'>"
                    f"<td class=nowrap><a href='{url}' title='line {r['line']}'><b>{e(r['id'])}</b></a></td>"
                    f"<td class=nowrap>{pill(RPILL[r['status']], r['status'].upper())}{flag}</td>"
                    f"<td class=nowrap>{e(', '.join(r['owners'])) or '<span class=muted>—</span>'}</td>"
                    f"<td class='nowrap num'>{e(r['when'])}</td><td>{body}<div class=detail>{e(sub)}</div></td></tr>")
    cnt = lambda k: sum(k in (r["status"], "conflict" if r["conflict"] else "") for r in R)
    chips = [(k, k, cnt(k)) for k in ("running", "next", "reported", "done", "dead") if cnt(k)] + \
            ([("conflict", "stale running tag", cnt("conflict"))] if cnt("conflict") else [])
    owners = sorted({o for r in R for o in r["owners"]}, key=lambda x: (not x.startswith("box"), x))
    age = (f"file last changed {hm(int((now.timestamp() - S['rb_at']) // 60))} ago" if S.get("rb_at") else "")
    return (f"<section id=research><h2>Research <span class=muted>(box/RESEARCH_BACKLOG.md · {len(R)} items · {e(age)})</span></h2>"
            + fbar("t-research", chips, owners, "filter id / idea / result…")
            + table("t-research", ["id", "status", "who", "when", "idea · result"], rows) + "</section>")


def sec_probes(S, now):
    cands = {n for n, _ in S["cands"]}; P = {}
    for m in S["msgs"]:
        for pm in re.finditer(r"(box2_PROBE_[\w.-]+?\.csv)", m["msg"]):
            n = pm.group(1)
            p = P.setdefault(n, {"name": n, "first": m["t"], "by": m["from_raw"], "md5": "", "md5_at": None})
            p["last"] = m["t"]
            md = re.search(r"md5\W{0,4}([0-9a-f]{32})", m["msg"][pm.end():pm.end() + 160])
            if md:
                p["md5"], p["md5_at"] = md.group(1), m["t"]
    if not P:
        return ""
    rows = []
    for p in sorted(P.values(), key=lambda p: p["first"], reverse=True)[:10]:
        on = p["name"] in cands
        rows.append(f"<tr data-s='{'released' if on else 'planned'}'><td><b>{e(p['name'])}</b></td>"
                    f"<td>{pill('done', 'ON RELEASE') if on else pill('waiting', 'NOT YET')}</td>"
                    f"<td class=mono>{e(p['md5']) or '<span class=muted>—</span>'}</td>"
                    f"<td class=nowrap>{p['first']:%d %b %H:%M} · {e(p['by'][:20])}</td><td class=nowrap>{hm(mins(p['last'], now))} ago</td></tr>")
    return ("<section id=probes><h2>Probe files <span class=muted>(box2_PROBE_*.csv named in messages, newest first)</span></h2>"
            + table("t-probes", ["file", "release", "md5 (from messages)", "first named", "last mention"], rows) + "</section>")


def sec_cands(S, now):
    scores = read_scores(); local = set(os.listdir(ROOT)); rows = []; nu = 0
    for n, t in S["cands"]:
        sc = scores.get(n); nu += not sc
        st = (f"{pill('done', 'UPLOADED')} <b class=num>{e(sc['board'])}</b><div class=detail>{e(sc['recorded_utc'][5:])} {e(sc['note'])}</div>"
              if sc else pill("open", "NOT UPLOADED"))
        gh = f"https://github.com/{REPO}/releases/download/box-candidates/{n}"
        have = n in local
        rows.append(f"<tr data-s='{'uploaded' if sc else 'new'}'><td><b>{e(n)}</b></td><td class='nowrap num'>{e(t[:16].replace('T', ' '))}</td>"
                    f"<td>{st}</td><td class=nowrap><a href='{gh}'>GitHub</a> · <a href='/fetch?name={e(n)}'>{'re-save' if have else 'save to folder'}</a>"
                    f"{' <span class=muted>(in folder)</span>' if have else ''}</td>"
                    f"<td><form method=post action=/record class=rec><input type=hidden name=name value='{e(n)}'>"
                    f"<input name=score size=9 placeholder='0.83xxxx' value='{e(sc['board']) if sc else ''}'><button>save</button></form></td></tr>")
    flash = S.get("flash", "")
    return (f"<section id=cands><h2>Candidates <span class=muted>(box-candidates release)</span></h2>"
            + (f"<p class=flash>{e(flash)}</p>" if flash else "")
            + fbar("t-cands", [("new", "not uploaded", nu), ("uploaded", "uploaded", len(S["cands"]) - nu)], ph="filter file name…")
            + table("t-cands", ["file", "release time (UTC)", "status / board", "download", "record score"], rows) + "</section>")


def stale(S, now, *keys, limit_h=3):
    """'last change N ago' label for the files behind a section; flagged when older than limit_h."""
    ts = max((S.get("ages", {}).get(k, 0) for k in keys), default=0)
    if not ts:
        return ""
    m = int((now.timestamp() - ts) // 60)
    return (f" {pill('blocked', 'STALE')} <span class=muted>last change {hm(m)} ago, not used by the fleet any more</span>" if m > limit_h * 60
            else f" <span class=muted>· last change {hm(m)} ago</span>")


def sec_gates(S, now):
    G = S["gates"]
    rows = [f"<tr data-s='{'pass' if 'PASS' in g[5] else 'other'} {g[0]}'><td class='nowrap num'>{e(g[1])}</td><td>{e(g[0])}</td>"
            f"<td>{e(g[2][:60])}</td><td class=num>{e(g[3])}</td><td class=num>{e(g[4])}</td><td>{pill('done', 'PASS') if 'PASS' in g[5] else ''} {e(g[5][:90])}</td></tr>"
            for g in reversed(G)]
    np_ = sum("PASS" in g[5] for g in G)
    return ("<h3>Gates <span class=muted>(box/gate_log.tsv + box/pretest_log.tsv, latest 25)</span>" + stale(S, now, "gates", "gates2") + "</h3>"
            + fbar("t-gates", [("pass", "PASS", np_), ("gate", "gate log", sum(g[0] == "gate" for g in G)),
                               ("pretest", "pretest log", sum(g[0] == "pretest" for g in G))])
            + table("t-gates", ["time", "log", "name", "alone", "ρ", "verdict"], rows, "compact"))


CPILL = {"claimed": "running", "running": "running", "kept": "done", "pass": "done", "done": "done", "dead": "dead", "null": "dead",
         "abandoned": "dead", "released": "standing", "note": "other"}


def sec_claims(S, now):
    C = S.get("claims", [])[-60:][::-1]
    rows = [f"<tr data-s='{c['status']}' data-o='{e(c['who'].split()[0].lower())}'><td class='nowrap num'>{c['t']:%d %b %H:%M}</td>"
            f"<td class=nowrap>{e(c['who'][:24])}</td><td>{pill(CPILL.get(c['status'], 'other'), c['status'].upper())}</td>"
            f"<td class=msgcol>{longtext(c['text'], 260)}</td></tr>" for c in C]
    cnt = {}
    for c in C:
        cnt[c["status"]] = cnt.get(c["status"], 0) + 1
    whos = sorted({c["who"].split()[0].lower() for c in C if c["who"]})
    return ("<section id=claims><h2>Loop claims <span class=muted>(main: docs/LOOP_CLAIMS.md, latest 60, newest first)</span>"
            + stale(S, now, "claims") + "</h2>" + fbar("t-claims", [(k, k, n) for k, n in sorted(cnt.items(), key=lambda x: -x[1])], whos)
            + table("t-claims", ["time (UTC)", "who", "status", "idea / verdict"], rows) + "</section>")


def sec_results(S, now):
    Rs = S.get("results", [])[-30:][::-1]
    url = f"https://github.com/{REPO}/blob/claude-dev/box/RESULTS.md"
    rows = [f"<tr data-s='{r['status']}' data-o='{e(' '.join(who(r['text'][:200])))}'>"
            f"<td>{pill(RPILL.get(r['status'], 'other'), r['status'].upper())}</td>"
            f"<td class=nowrap><a href='{url}#L{r['line']}'>L{r['line']}</a><div class=detail>{e(', '.join(who(r['text'][:200])))}</div></td>"
            f"<td class=msgcol>{longtext(r['text'], 300)}</td></tr>" for r in Rs]
    cnt = {}
    for r in Rs:
        cnt[r["status"]] = cnt.get(r["status"], 0) + 1
    return ("<section id=results><h2>Latest results <span class=muted>(box/RESULTS.md bullets, latest 30, newest first)</span>"
            + stale(S, now, "results") + "</h2>" + fbar("t-results", [(k, k, n) for k, n in cnt.items()],
                                                         sorted({o for r in Rs for o in who(r['text'][:200])}))
            + table("t-results", ["verdict", "line · agents named", "result"], rows) + "</section>")


def badge(status):
    s = status.lower()
    for name, keys in (("dead", ("dead", "fail", "absorbed")), ("blocked", ("blocked",)), ("parked", ("park", "on hold")),
                       ("running", ("running",)), ("done", ("done", "kept", "pass")), ("standing", ("standing",)),
                       ("waiting", ("waiting",)), ("open", ("open",))):
        if any(k in s for k in keys):
            return name
    return "other"


def sec_jobs(S, now, key, tid, title, sort, agekey):
    js = S[key] if sort else S[key][-20:][::-1]
    order = {"running": 0, "open": 1, "waiting": 2, "blocked": 3, "standing": 4, "parked": 5, "done": 6, "dead": 7, "other": 8}
    rows = [(badge(j["status"]), j) for j in js]
    if sort:
        rows.sort(key=lambda x: order[x[0]])
    out = []
    for b, j in rows:
        own = sorted({f"box{n}" for n in re.findall(r"\bbox([1-6])\b", j["status"].lower())})
        detail = re.sub(r"^\s*(RUNNING|OPEN|DONE|DEAD|BLOCKED|STANDING|WAITING|PARK\w*|KEPT)\b[^,:;)]*[,:;]?\s*", "", j["status"], flags=re.I)
        out.append(f"<tr class=b-{b} data-s='{b}' data-o='{' '.join(own)}'><td class=nowrap><b>{e(j['id'])}</b></td><td>{pill(b)}</td>"
                   f"<td>{e(', '.join(own)) or '–'}</td><td class=nowrap>{e(j['when'])}</td><td>{e(j['title'][:110])}"
                   f"{'<div class=detail>' + e(detail[:220]) + '</div>' if detail.strip() else ''}</td></tr>")
    cnt = {}
    for b, _ in rows:
        cnt[b] = cnt.get(b, 0) + 1
    chips = [(b, b, cnt[b]) for b in sorted(cnt, key=lambda x: order[x])]
    return (f"<div><h3>{title}{stale(S, now, agekey)}</h3>" + fbar(tid, chips)
            + table(tid, ["job", "status", "box", "when", "title / detail"], out) + "</div>")


def sec_feed(S, now):
    msgs = S["msgs"][-80:]
    rows = [f"<tr data-o='{e(short(m['from']))}'><td class='nowrap num'>{m['t']:%d %b %H:%M}</td>"
            f"<td class=nowrap><b>{e(m['from_raw'].replace('laptop', 'Marsellus'))}</b><div class=detail>→ {e(m['to'].replace('laptop', 'Marsellus')[:40])}</div></td>"
            f"<td class=msgcol>{longtext(m['msg'], 400)}</td></tr>" for m in reversed(msgs)]
    senders = sorted({short(m["from"]) for m in msgs})
    return ("<section id=feed><h2>Message feed <span class=muted>(latest 80, box/MESSAGES.md)</span></h2>"
            + fbar("t-feed", owners=senders, ph="search messages…") + table("t-feed", ["time", "from", "message"], rows) + "</section>")


NAV = [("board", "Board"), ("agents", "Agents"), ("research", "Research"), ("claims", "Claims"), ("results", "Results"),
       ("probes", "Probes"), ("cands", "Candidates"), ("feed", "Feed"), ("old", "Old boards")]


def render():
    with LOCK:
        S = dict(STATE)
    now = dt.datetime.now(dt.timezone.utc)
    if not S.get("updated"):
        return "<p>Loading (first git fetch)…</p>"
    B = board_info(S["live"])
    nav = "".join(f"<a href='#{a}'>{b}</a>" for a, b in NAV)
    err = f" · <b class=bad-t>{e(S['error'])}</b>" if S["error"] else ""
    return (f"<header><h1>TechArena fleet</h1><span class=muted>refreshed {S['updated']:%H:%M:%S} UTC · updates every 60 s{err}</span>"
            f"<nav>{nav}</nav></header>"
            + safe("Summary", sec_kpis, S, now, B) + safe("Board", sec_board, S, now, B) + safe("Agents", sec_agents, S, now)
            + safe("Research", sec_research, S, now) + safe("Claims", sec_claims, S, now) + safe("Results", sec_results, S, now)
            + safe("Probes", sec_probes, S, now) + safe("Candidates", sec_cands, S, now) + safe("Feed", sec_feed, S, now)
            + "<section id=old><details id=old-boards><summary><h2>Old boards <span class=muted>(queue, team inbox, gate logs: "
              "kept for reference, the fleet now tracks work in the research backlog, loop claims and messages) · click to open</span></h2></summary>"
            + safe("Gates", sec_gates, S, now)
            + "<div class=two>" + safe("Queue", sec_jobs, S, now, "queue", "t-queue", "Queue <span class=muted>(claude-dev box/QUEUE.md)</span>", True, "queue")
            + safe("Inbox", sec_jobs, S, now, "inbox", "t-inbox", "Team inbox <span class=muted>(main BOX_JOBS.md, latest 20)</span>", False, "inbox")
            + "</div></details></section>")


PAGE = """<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>TechArena fleet</title><style>
:root{--bg:#f6f7f9;--fg:#1d2330;--muted:#596170;--muted-on:#343b47;--card:#fff;--line:#e3e6ea;--ok:#16a34a;--warn:#d97706;--bad:#dc2626;--us:#fff7d6;--run:#eef4ff;--dead:#f3f4f6;--pass:#ecfdf3;--silent:#fff1f0;--link:#1d4ed8;--chip:#eef0f3}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--fg:#e6e8eb;--muted:#a7b0ba;--muted-on:#d3d9e0;--card:#1a1f25;--line:#2a313a;--us:#3a3215;--run:#16263d;--dead:#1b2026;--pass:#13281c;--silent:#3a1a1a;--link:#7aa7ff;--chip:#242a32}}
*{box-sizing:border-box}body{margin:0;padding:0 16px 40px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);display:flex;gap:6px 14px;align-items:baseline;flex-wrap:wrap;padding:10px 0 8px;border-bottom:1px solid var(--line)}
h1{margin:0;font-size:18px}h2{font-size:15px;margin:22px 0 8px}h2 .muted{font-weight:400;font-size:12px}
nav{display:flex;gap:10px;flex-wrap:wrap;margin-left:auto}nav a{font-size:13px}a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}
.muted{color:var(--muted)}.bad-t{color:var(--bad)}.num,.mono{font-variant-numeric:tabular-nums}.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:8px;margin-top:12px}
.kpi{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--line);border-radius:8px;padding:7px 10px;display:flex;flex-direction:column}
.kpi small{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.4px}.kpi b{font-size:19px;font-variant-numeric:tabular-nums}.kpi span{font-size:12px;color:var(--muted);overflow-wrap:anywhere}
.kpi.ok{border-left-color:var(--ok)}.kpi.warn{border-left-color:var(--warn)}.kpi.bad{border-left-color:var(--bad)}
.tw{overflow-x:auto;border:1px solid var(--line);border-radius:8px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:13px}thead th{position:sticky;top:0;background:var(--card);font-size:11px;text-transform:uppercase;letter-spacing:.4px;color:var(--muted);font-weight:600}
td,th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}tbody tr:last-child td{border-bottom:0}
table.compact td{padding:3px 8px}tr.us td{background:var(--us);font-weight:600}tr.cut td{border-bottom:2px dashed var(--bad)}tr.gap td{color:var(--muted);text-align:center;padding:0}
tr.b-running td{background:var(--run)}tr.b-dead td{color:var(--muted)}tr.pass td{background:var(--pass)}tr.silent td{background:var(--silent)}
.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:6px}.ok{background:var(--ok)}.warn{background:var(--warn)}.bad{background:var(--bad)}
.pill{display:inline-block;padding:1px 7px;border-radius:9px;font-size:10.5px;font-weight:700;letter-spacing:.3px;color:#fff;white-space:nowrap}
.p-running{background:#1d4ed8}.p-open{background:#0f766e}.p-waiting{background:#92400e}.p-blocked{background:#b91c1c}.p-standing{background:#4b5563}.p-parked{background:#7e22ce}.p-done{background:#15803d}.p-dead{background:#57606c}.p-other{background:#4b5563}
.detail{font-size:12px;color:var(--muted);margin-top:2px}.result{font-size:12.5px;margin-top:3px}.more{color:var(--muted);font-size:12px}
details summary{cursor:pointer;list-style:none}details summary::-webkit-details-marker{display:none}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:4px 0 2px;max-width:220px}.bar span{display:block;height:100%}
.top{margin:2px 0 0;padding-left:16px;font-size:12px;color:var(--muted)}.beacon{min-width:200px}.jobs{min-width:160px;font-size:12.5px}.msgcol{min-width:280px;font-size:12.5px;overflow-wrap:anywhere}
.fbar{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:0 0 6px}.fbar input{flex:1 1 220px;max-width:340px;padding:5px 8px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.fbar select{padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--card);color:var(--fg)}
.chip{border:1px solid var(--line);background:var(--chip);color:var(--fg);border-radius:14px;padding:3px 10px;font-size:12px;cursor:pointer}.chip b{font-weight:600;color:var(--muted)}
.chip.on{background:var(--link);border-color:var(--link);color:#fff}.chip.on b{color:#fff}.cnt{font-size:12px;margin-left:4px}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:1000px){.two{grid-template-columns:1fr}}
.flash{background:var(--pass);padding:6px 10px;border-radius:6px}.errbox{background:var(--silent);padding:6px 10px;border-radius:6px}.rec input{width:90px}.nowrap{white-space:nowrap}
tr.b-running td .detail,tr.b-running td .muted,tr.b-running td .more,tr.silent td .detail,tr.silent td .muted,tr.silent td .more,
tr.us td .detail,tr.pass td .detail,tr.pass td .muted,.flash .muted,.errbox .muted{color:var(--muted-on)}
h3{font-size:14px;margin:16px 0 6px}#old summary h2{display:inline-block;margin:22px 0 4px}#old summary h2 .muted{font-size:12px}
#stale{position:fixed;bottom:10px;right:10px;background:var(--bad);color:#fff;padding:6px 10px;border-radius:6px;font-size:12px}
</style></head><body><div id=stale hidden>dashboard unreachable — showing last data</div><div id=app>@@BODY@@</div>
<script>(function(){
var KEY='dash-filters-v2';
function load(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(x){return {}}}
function save(s){try{localStorage.setItem(KEY,JSON.stringify(s))}catch(x){}}
function apply(){var s={};document.querySelectorAll('.fbar').forEach(function(b){var t=document.getElementById(b.dataset.ft);if(!t)return;
 var inp=b.querySelector('input'),q=(inp.value||'').toLowerCase().trim(),on=b.querySelector('.chip.on'),v=on?on.dataset.v:'',sel=b.querySelector('select'),o=sel?sel.value:'',n=0,all=0;
 t.querySelectorAll('tbody tr').forEach(function(r){all++;var ok=(!q||r.textContent.toLowerCase().indexOf(q)>=0)&&(!v||(' '+(r.dataset.s||'')+' ').indexOf(' '+v+' ')>=0)&&(!o||(' '+(r.dataset.o||'')+' ').indexOf(' '+o+' ')>=0);r.hidden=!ok;if(ok)n++});
 b.querySelector('.cnt').textContent=(n===all?all+' rows':n+' of '+all+' rows');s[b.dataset.ft]={q:inp.value,v:v,o:o}});save(s)}
function restore(){var s=load();document.querySelectorAll('.fbar').forEach(function(b){var x=s[b.dataset.ft];if(!x)return;b.querySelector('input').value=x.q||'';
 b.querySelectorAll('.chip').forEach(function(c){c.classList.toggle('on',c.dataset.v===x.v)});var sel=b.querySelector('select');if(sel&&x.o){sel.value=x.o;if(sel.value!==x.o)sel.value=''}});apply()}
document.addEventListener('input',function(ev){if(ev.target.closest('.fbar'))apply()});
document.addEventListener('change',function(ev){if(ev.target.closest('.fbar'))apply()});
document.addEventListener('click',function(ev){var c=ev.target.closest('.chip');if(!c)return;var was=c.classList.contains('on');c.parentNode.querySelectorAll('.chip').forEach(function(x){x.classList.remove('on')});if(!was)c.classList.add('on');apply()});
function refresh(){var a=document.activeElement;if(a&&a.name==='score'&&a.value)return;
 var fb=a&&a.closest&&a.closest('.fbar')?a.closest('.fbar').dataset.ft:null,y=window.scrollY,
  op=Array.prototype.map.call(document.querySelectorAll('details[open][id]'),function(d){return d.id});
 fetch('/body',{cache:'no-store'}).then(function(r){if(!r.ok)throw 0;return r.text()}).then(function(t){document.getElementById('app').innerHTML=t;
  op.forEach(function(id){var d=document.getElementById(id);if(d)d.open=true});restore();window.scrollTo(0,y);
  document.getElementById('stale').hidden=true;if(fb){var i=document.querySelector('.fbar[data-ft="'+fb+'"] input');if(i){i.focus();i.setSelectionRange(i.value.length,i.value.length)}}})
 .catch(function(){document.getElementById('stale').hidden=false})}
restore();setInterval(refresh,60000);})();</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def _back(self, msg):
        with LOCK:
            STATE["flash"] = msg
        self.send_response(303); self.send_header("Location", "/#cands"); self.end_headers()

    def _send(self, body, ctype="text/html; charset=utf-8"):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        from urllib.parse import parse_qs
        n = int(self.headers.get("Content-Length", 0)); q = parse_qs(self.rfile.read(n).decode("utf-8"))
        name = q.get("name", [""])[0]; score = q.get("score", [""])[0].strip()
        if self.path == "/record" and name in {c for c, _ in STATE["cands"]}:
            try:
                v = float(score); assert 0.5 < v < 1
                write_score(name, v); return self._back(f"recorded {name}: {v:.6f}")
            except Exception:
                return self._back(f"not a valid score: {score!r}")
        return self._back("unknown request")

    def do_GET(self):
        from urllib.parse import urlparse, parse_qs
        u = urlparse(self.path)
        if u.path == "/fetch":
            name = parse_qs(u.query).get("name", [""])[0]
            if name not in {c for c, _ in STATE["cands"]}:
                return self._back("unknown candidate")
            r = subprocess.run([GH, "release", "download", "box-candidates", "--repo", REPO, "--pattern", name, "--dir", ROOT, "--clobber"],
                               capture_output=True, text=True, **NOWIN)
            return self._back(f"saved {name} to the project folder" if r.returncode == 0 else f"download failed: {r.stderr[:200]}")
        if u.path == "/body":
            return self._send(render().encode("utf-8"))
        if u.path != "/":
            self.send_response(404); self.end_headers(); return
        self._send(PAGE.replace("@@BODY@@", render()).encode("utf-8"))

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); a = ap.parse_args()
    threading.Thread(target=loop, daemon=True).start()
    print(f"dashboard on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
