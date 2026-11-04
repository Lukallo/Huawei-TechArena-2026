#!/usr/bin/env python3
"""Local live dashboard for the boxes and agents: http://localhost:8765 (auto-refreshes every 60 s).

  python tools/dashboard.py [--port 8765]

Every 60 s it runs `git fetch` and reads, without touching the working tree:
  origin/claude-dev: box/MESSAGES.md (who said what, when), box/QUEUE.md (J-jobs), box/gate_log.tsv
  origin/main:       agent-exchange/BOX_JOBS.md (team inbox), leaderboard/live.md + history.csv
and every 5 min the `box-candidates` release (via gh). Standard library only.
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
AGENTS = ["laptop", "box1", "box2", "box3", "box4", "box5", "box6", "magpie", "wolf", "lee", "vincent", "butch", "jules"]
DISPLAY = {"laptop": "Marsellus · coordinator (laptop)", "box6": "osprey · researcher (box6)", "box3": "box3 · researcher",
           "magpie": "magpie · discovery (laptop)", "box1": "box1 · executor", "box2": "box2 · combo builder",
           "box4": "box4 · executor", "box5": "box5 · executor", "wolf": "wolf · cloud loop", "lee": "lee · intel / mechanisms",
           "vincent": "vincent · interaction re-derivation", "butch": "butch · private-score lane",
           "jules": "jules · posterior-predictive offsets"}
dname = lambda a: DISPLAY.get(a, a)
STATE = {"updated": None, "error": "", "cands": [], "cands_at": 0, "load": {}, "load_at": 0}
LOCK = threading.Lock()


def git(*a):
    return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout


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
        m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d) UTC \| (.+?) → (.+?) \| (.*)$", line)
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


BADGES = [("dead", ("dead", "fail", "absorbed")), ("blocked", ("blocked",)), ("parked", ("park", "on hold")),
          ("running", ("running",)), ("done", ("done", "kept", "pass")), ("standing", ("standing",)),
          ("waiting", ("waiting",)), ("open", ("open",))]


def badge(status):
    s = status.lower()
    for name, keys in BADGES:
        if any(k in s for k in keys):
            return name
    return "other"


def owners(status):
    s = status.lower()
    found = set(re.findall(r"\bbox([1-6])\b", s))
    if re.search(r"running box(\b|\s|\()", s) and not re.search(r"running box[2-6]", s):
        found.add("1")                                     # "RUNNING box" without a number = box1
    return {f"box{n}" for n in found}


def refresh():
    git("fetch", "-q", "--no-write-fetch-head", "origin")
    msgs = parse_messages(show("origin/claude-dev", "box/MESSAGES.md"))
    queue = parse_jobs(show("origin/claude-dev", "box/QUEUE.md"), r"^## (J\d+) \[([^\]]*)\]\s*(.*)$")
    inbox = parse_jobs(show("origin/main", "agent-exchange/BOX_JOBS.md"), r"^## (JOB-[\w-]+) \[([^\]]*)\]\s*(.*)$")
    gl = list(csv.reader(io.StringIO(show("origin/claude-dev", "box/gate_log.tsv")), delimiter="\t"))
    gates = [r for r in gl[1:] if len(r) >= 7 and not r[0].startswith(("<", "=", ">"))][-14:]
    live = show("origin/main", "leaderboard/live.md")
    research = []   # box/RESEARCH_BACKLOG.md: "- Rnn ... [running: who]" / "1. **Rnn ...** [running: ...]"
    for l in show("origin/claude-dev", "box/RESEARCH_BACKLOG.md").splitlines():
        m = re.match(r"^\s*(?:-|\d+\.)\s+\**(R\d+|L\d+)\b\s*(.*)$", l)
        if m:
            st = re.search(r"\[(running|dead|pass)[^\]]*\]", l, re.I)
            research.append({"id": m.group(1), "title": re.sub(r"\*\*|\[(running|dead|pass)[^\]]*\]", "", m.group(2)).strip(" :"),
                             "status": st.group(0)[1:-1] if st else "next"})
    try:
        lbtail = open(os.path.join(ROOT, "box", "logs", "leaderboard.out"), encoding="utf-8", errors="replace").read().splitlines()[-1]
    except Exception:
        lbtail = ""
    hist = list(csv.DictReader(io.StringIO(show("origin/main", "leaderboard/history.csv"))))
    ours = [(h["time"], h["score"]) for h in hist if h.get("team") == "Learn2RecSmartly"]
    if time.time() - STATE["cands_at"] > 300 and os.path.exists(GH):
        r = subprocess.run([GH, "release", "view", "box-candidates", "--repo", REPO, "--json", "assets"],
                           capture_output=True, text=True)
        try:
            a = json.loads(r.stdout)["assets"]
            STATE["cands"] = sorted(((x["name"], x["updatedAt"]) for x in a if x["name"].endswith(".csv")), key=lambda x: x[1], reverse=True)
            STATE["cands_at"] = time.time()
        except Exception:
            pass
    if time.time() - STATE["load_at"] > 50 and os.path.exists(GH):
        d = os.path.join(ROOT, "box", "logs", "status_dl"); os.makedirs(d, exist_ok=True)
        subprocess.run([GH, "release", "download", "box-status", "--repo", REPO, "--pattern", "*.json", "--dir", d, "--clobber"],
                       capture_output=True, text=True)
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
        STATE.update(msgs=msgs, queue=queue, inbox=inbox, gates=gates, live=live, ours=ours, research=research, lbtail=lbtail,
                     updated=dt.datetime.now(dt.timezone.utc), error="")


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
        except Exception as e:
            with LOCK:
                STATE["error"] = repr(e)
        time.sleep(60)


def ago(t, now):
    m = max(0, int((now - t).total_seconds() // 60))
    return f"{m} min ago" if m < 120 else f"{m // 60} h {m % 60} min ago"


def dot(t, now):
    m = (now - t).total_seconds() / 60
    return "ok" if m < 45 else ("warn" if m < 120 else "bad")


def render():
    with LOCK:
        S = dict(STATE)
    now = dt.datetime.now(dt.timezone.utc)
    e = html.escape
    if not S.get("updated"):
        return "<p>Loading (first git fetch)…</p>"
    msgs = S["msgs"]
    jobs_all = S["queue"] + S["inbox"]
    cards = []
    for a in AGENTS:
        mine = [m for m in msgs if m["from"] == a]
        last = mine[-1] if mine else None
        running = [j for j in jobs_all if "running" in j["status"].lower() and a in owners(j["status"])]
        jl = "".join(f"<li><b>{e(j['id'])}</b> {e(j['title'][:90])}</li>" for j in running) or "<li class=muted>no claimed RUNNING job</li>"
        Lb = S.get("load", {}).get(a)
        alive = ""
        if Lb:
            sec = int(now.timestamp() - Lb["t"])
            acls = "ok" if sec < 150 else ("warn" if sec < 600 else "bad")
            alive = f"<span class='pill p-{'done' if acls == 'ok' else ('waiting' if acls == 'warn' else 'blocked')}'>alive {sec}s ago</span> "
        if last:
            head = f"<span class='dot {dot(last['t'], now)}'></span><b>{e(dname(a))}</b> {alive}<span class=muted>last post {ago(last['t'], now)}</span>"
            mt = last["msg"]
            body = (f"<p class=msg>{e(mt)}</p>" if len(mt) <= 360 else
                    f"<details class=msg><summary>{e(mt[:360])}… <span class=more>more</span></summary>{e(mt[360:])}</details>")
        else:
            head = f"<span class='dot bad'></span><b>{e(dname(a))}</b> {alive}<span class=muted>no posts</span>"; body = ""
        L = S.get("load", {}).get(a)
        if L:
            agem = int((now.timestamp() - L["t"]) // 60); frac = L["load5"] / max(L["cores"], 1)
            memu = 1 - L["mem_avail_gb"] / max(L["mem_total_gb"], 1)
            col = "ok" if frac < 0.8 else ("warn" if frac < 1.1 else "bad")
            tops = "".join(f"<li>{t['cpu']:.0f}% · {t['rss_gb']} GB · {e(t['cmd'][:70])}</li>" for t in L["top"][:3])
            loadh = (f"<div class=load><div class=bar><span class={col} style='width:{min(frac, 1.5) / 1.5 * 100:.0f}%'></span></div>"
                     f"<small>load {L['load5']:.0f}/{L['cores']} cores ({frac:.0%}) · RAM {memu:.0%} of {L['mem_total_gb']:.0f} GB · "
                     f"disk {L['disk_free_gb']} GB free · {L['python_procs']} py · {agem} min ago</small><ul class=top>{tops}</ul></div>")
        else:
            loadh = "<div class='load muted'><small>no load beacon yet</small></div>"
        cards.append(f"<div class=card><div>{head}</div>{loadh}{body}<ul>{jl}</ul></div>")
    live = S["live"].splitlines()
    summary = next((l for l in live if l.startswith("**Learn2RecSmartly")), "")
    rows = [l for l in live if l.startswith("| ") and not l.startswith("| #") and not l.startswith("|---")]
    ri = next((i for i, l in enumerate(rows) if "Learn2RecSmartly" in l), 0)
    near = rows[:3] + (["| … | | | |"] if ri > 8 else []) + rows[max(3, ri - 5): ri + 3]
    def cells(l):
        return [c.strip() for c in l.strip("|").split("|")]
    lb = "".join("<tr" + (" class=us" if "Learn2RecSmartly" in l else "") + ">" +
                 "".join(f"<td>{e(c.replace('**', ''))}</td>" for c in cells(l)) + "</tr>" for l in near)
    gates = "".join(f"<tr class={'pass' if 'PASS' in g[6] else 'fail'}><td>{e(g[0])}</td><td>{e(g[1])}</td><td>{e(g[3])}</td><td>{e(g[4])}</td><td>{e(g[6])}</td></tr>"
                    for g in reversed(S["gates"]))
    order = {"running": 0, "open": 1, "waiting": 2, "blocked": 3, "standing": 4, "parked": 5, "done": 6, "dead": 7, "other": 8}
    def jobrows(js, sort):
        rows = [(badge(j["status"]), j) for j in js]
        if sort:
            rows.sort(key=lambda x: order[x[0]])
        out = []
        for b, j in rows:
            own = ", ".join(sorted(owners(j["status"]))) or "–"
            detail = re.sub(r"^\s*(RUNNING|OPEN|DONE|DEAD|BLOCKED|STANDING|WAITING|PARK\w*|KEPT)\b[^,:;)]*[,:;]?\s*", "", j["status"], flags=re.I)
            out.append(f"<tr class=b-{b}><td><b>{e(j['id'])}</b></td><td><span class='pill p-{b}'>{b.upper()}</span></td>"
                       f"<td>{e(own)}</td><td class=nowrap>{e(j['when'])}</td><td>{e(j['title'][:110])}"
                       f"{'<div class=detail>' + e(detail[:220]) + '</div>' if detail.strip() else ''}</td></tr>")
        hdr = "<tr><th>job</th><th>status</th><th>box</th><th>when</th><th>title / detail</th></tr>"
        return hdr + "".join(out)
    q = jobrows(S["queue"], True); ib = jobrows(S["inbox"][-16:][::-1], False)
    scores = read_scores(); local = set(os.listdir(ROOT))
    crow = []
    for n, t in S["cands"]:
        sc = scores.get(n)
        st = (f"<span class='pill p-done'>UPLOADED</span> <b>{e(sc['board'])}</b> <span class=muted>{e(sc['recorded_utc'][5:])} {e(sc['note'])}</span>"
              if sc else "<span class='pill p-open'>NOT UPLOADED</span>")
        gh = f"https://github.com/{REPO}/releases/download/box-candidates/{n}"
        have = n in local
        crow.append(f"<tr><td><b>{e(n)}</b><div class=detail>{e(t[:16].replace('T', ' '))} UTC</div></td><td>{st}</td>"
                    f"<td class=nowrap><a href='{gh}'>GitHub</a> · <a href='/fetch?name={e(n)}'>{'re-save' if have else 'save to folder'}</a>"
                    f"{' <span class=muted>(in folder)</span>' if have else ''}</td>"
                    f"<td><form method=post action=/record class=rec><input type=hidden name=name value='{e(n)}'>"
                    f"<input name=score size=9 placeholder='0.83xxxx' value='{e(sc['board']) if sc else ''}'><button>save</button></form></td></tr>")
    cands = "<tr><th>file</th><th>status / board</th><th>download</th><th>record score</th></tr>" + "".join(crow)
    flash = S.get("flash", "")
    ours = " → ".join(s for _, s in S["ours"][-8:])
    rorder = {"running": 0, "next": 1, "pass": 2, "dead": 3}
    rrows = []
    for r in sorted(S.get("research", []), key=lambda r: rorder.get(r["status"].split(":")[0].lower(), 9)):
        k = r["status"].split(":")[0].lower(); b = {"running": "running", "next": "open", "pass": "done", "dead": "dead"}.get(k, "other")
        rrows.append(f"<tr class=b-{b}><td><b>{e(r['id'])}</b></td><td><span class='pill p-{b}'>{k.upper()}</span></td>"
                     f"<td>{e(r['title'][:140])}<div class=detail>{e(r['status'][len(k) + 1:].strip()[:220])}</div></td></tr>")
    research = "<tr><th>id</th><th>status</th><th>idea / result</th></tr>" + "".join(rrows)
    lbwarn = ("<p class=flash>Leaderboard tracker paused: auth expired; refresh ~/.lb_auth</p>"
              if "auth" in S.get("lbtail", "").lower() and "expired" in S.get("lbtail", "").lower() else "")
    feed = "".join(f"<tr><td class=nowrap>{m['t']:%d %b %H:%M}</td><td class=nowrap>{e(m['from_raw'].replace('laptop', 'Marsellus'))} → {e(m['to'].replace('laptop', 'Marsellus'))}</td><td class=full>{e(m['msg'])}</td></tr>" for m in reversed(msgs[-15:]))
    return f"""
<header><h1>TechArena fleet</h1><span class=muted>refreshed {S['updated']:%H:%M:%S} UTC · page reloads every 60 s {('· <b class=bad-t>' + e(S['error']) + '</b>') if S['error'] else ''}</span></header>
<section class=board><h2>Board</h2>{lbwarn}<p class=big>{e(summary.replace('**', ''))}</p><p class=muted>our history: {e(ours)}</p>
<table>{lb}</table></section>
<h2>Boxes and agents</h2><div class=grid>{''.join(cards)}</div>
<section><h2>Research (box/RESEARCH_BACKLOG.md)</h2><table>{research}</table></section>
<section><h2>Latest gates</h2><table><tr><th>time</th><th>family</th><th>alone</th><th>ρ</th><th>verdict</th></tr>{gates}</table></section>
<section><h2>Candidates (box-candidates)</h2>{('<p class=flash>' + e(flash) + '</p>') if flash else ''}<table>{cands}</table></section>
<div class=two><section><h2>Queue (claude-dev)</h2><table>{q}</table></section><section><h2>Team inbox (main, latest)</h2><table>{ib}</table></section></div>
<section><h2>Message feed</h2><table class=feed>{feed}</table></section>"""


PAGE = """<!doctype html><html><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<meta http-equiv=refresh content=60><title>TechArena fleet</title><style>
:root{--bg:#f6f7f9;--fg:#1d2330;--muted:#6b7280;--card:#fff;--line:#e3e6ea;--ok:#16a34a;--warn:#d97706;--bad:#dc2626;--us:#fff7d6;--run:#e8f1ff;--dead:#f3f4f6;--pass:#ecfdf3}
@media (prefers-color-scheme:dark){:root{--bg:#111418;--fg:#e6e8eb;--muted:#9aa3ad;--card:#1a1f25;--line:#2a313a;--us:#3a3215;--run:#16263d;--dead:#1f242b;--pass:#13281c}}
body{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}
header{display:flex;gap:12px;align-items:baseline;flex-wrap:wrap}h1{margin:0 0 4px;font-size:20px}h2{font-size:15px;margin:18px 0 8px}
.muted{color:var(--muted)}.big{font-size:16px;margin:4px 0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}.card ul{margin:6px 0 0;padding-left:18px}.msg{margin:6px 0;font-size:13px}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}.ok{background:var(--ok)}.warn{background:var(--warn)}.bad{background:var(--bad)}.bad-t{color:var(--bad)}
table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13px}
td,th{padding:4px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}tr.us td{background:var(--us);font-weight:600}
tr.run td{background:var(--run)}tr.dead td{background:var(--dead);color:var(--muted)}tr.pass td{background:var(--pass)}
.two{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:900px){.two{grid-template-columns:1fr}}
.feed td:first-child{white-space:nowrap}.nowrap{white-space:nowrap}.flash{background:var(--pass);padding:6px 10px;border-radius:6px}.rec input{width:90px}a{color:#2563eb}.full{white-space:pre-wrap;word-break:break-word}.detail{font-size:12px;color:var(--muted);margin-top:2px}.more{color:var(--muted);font-size:12px}details.msg summary{cursor:pointer;list-style:none}.pill{display:inline-block;padding:1px 7px;border-radius:9px;font-size:11px;font-weight:700;letter-spacing:.3px;color:#fff}.p-running{background:#2563eb}.p-open{background:#0d9488}.p-waiting{background:#a16207}.p-blocked{background:#dc2626}.p-standing{background:#6b7280}.p-parked{background:#9333ea}.p-done{background:#16a34a}.p-dead{background:#9ca3af}.p-other{background:#6b7280}tr.b-dead td{color:var(--muted)}tr.b-running td{background:var(--run)}.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin:6px 0 2px}.bar span{display:block;height:100%}.top{margin:2px 0 0;padding-left:16px;font-size:12px;color:var(--muted)}</style></head><body>@@BODY@@</body></html>"""


class H(BaseHTTPRequestHandler):
    def _back(self, msg):
        with LOCK:
            STATE["flash"] = msg
        self.send_response(303); self.send_header("Location", "/"); self.end_headers()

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
                               capture_output=True, text=True)
            return self._back(f"saved {name} to the project folder" if r.returncode == 0 else f"download failed: {r.stderr[:200]}")
        if u.path != "/":
            self.send_response(404); self.end_headers(); return
        body = PAGE.replace("@@BODY@@", render()).encode("utf-8")
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8765); a = ap.parse_args()
    threading.Thread(target=loop, daemon=True).start()
    print(f"dashboard on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
