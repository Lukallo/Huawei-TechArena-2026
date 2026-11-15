"""VM job: build the round-4 zip = the round-3 shipped zip with ONE change, config.json -> warm rule 'mode2'
(the user's most-clicked valid past click, tie -> most recent; warm_rule 'last' OFF). solution.py is NOT touched:
the script refuses a base whose solution.py md5 is not the round-3 one (d22c43f5..., commit 3a3582fe).
Owner: Nihal. Branch nihal/r4-mode2. Nothing installed, no network. Writes ONLY into --out.

  python r4_mode2_build.py --base ~/venue_work/jobs/<n>/model_r3last.zip --data ~/data/round-4/phase-2-round-4-input
      --check ~/tk_r3b/tk/venue/solution/check_local.py --out ~/venue_work/jobs/<m>

Optional --early-s N: also set early_s (default: keep the zip's value, 60). On a laptop the 683 MB round-4
feedback.jsonl took 121 s to read, so 14,080 rows (3.5 %) were yielded with plain popularity before the re-offer picks
were ready. Only raise it if check_local's 'events:' line shows the read is that slow on the VM too.

Why (round-3 labels = round-4 population; nihal/r4/README.md):
  R3 window split at day 2 / day 3 (history incl. early-window repeats, as R4's history now has):
      mode2 vs last  +1.34 (SE 0.10) / +2.37 (SE 0.15) points of pick-hit;  missdecay/ratio -5 to -12 points.
  R3 pre-window history (no repeats): mode2 = last (+0.17, SE 0.04).  R4 history: 24.8 % of user-item pairs re-clicked.
Output: <out>/model_r4mode2.zip, check_local.log, summary.txt (last line GO / NO-GO).
"""
import argparse, hashlib, json, os, re, subprocess, sys, time, zipfile

SOL_MD5 = "d22c43f5706146c61ba80eb8685f55e8"
SETTINGS = {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "", "new_user_item": "prev_round"}
NL = chr(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", default="")
    ap.add_argument("--timeout", default="240")
    ap.add_argument("--early-s", type=float, default=None)
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(out, exist_ok=True)
    summ = open(os.path.join(out, "summary.txt"), "w")

    def say(m):
        print(m, flush=True)
        summ.write(m + NL)
        summ.flush()

    zi = zipfile.ZipFile(os.path.expanduser(a.base))
    names = [i.filename for i in zi.infolist()]
    for need in ("solution.py", "config.json"):
        if need not in names:
            say(f"NO-GO: base zip has no {need} at its root: {names[:20]}")
            return 1
    got = hashlib.md5(zi.read("solution.py")).hexdigest()
    if got != SOL_MD5:
        say(f"NO-GO: base solution.py md5 {got} != round-3 {SOL_MD5}; use the round-3 shipped zip")
        return 1
    old = json.loads(zi.read("config.json"))
    cfg = dict(old)
    s = dict(old.get("settings", {}))
    s.update(SETTINGS)
    if a.early_s is not None:
        s["early_s"] = a.early_s
    cfg["settings"] = s
    dst = os.path.join(out, "model_r4mode2.zip")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zo:
        for i in zi.infolist():
            zo.writestr(i, json.dumps(cfg) if i.filename == "config.json" else zi.read(i.filename))
    zc = zipfile.ZipFile(dst)
    say(f"built {dst}: {len(names)} files, solution.py md5 {hashlib.md5(zc.read('solution.py')).hexdigest()}")
    say(f"config: base {json.dumps(old)} -> new {zc.read('config.json').decode()}")
    if not a.check:
        say("check_local skipped (no --check)")
        return 0
    env = dict(os.environ, VENUE_WORK=os.path.join(out, "work"))
    t0 = time.time()
    jf = os.path.join(out, "check_local.json")
    p = subprocess.run([sys.executable, os.path.expanduser(a.check), dst, os.path.expanduser(a.data),
                        "--timeout", a.timeout, "--json", jf], capture_output=True, text=True, env=env)
    log = (p.stdout or "") + (p.stderr or "")
    try:
        log += NL + "== check_local.json log_tail ==" + NL + json.load(open(jf)).get("log_tail", "")
    except Exception as e:  # noqa: BLE001
        log += NL + f"(no check_local.json: {type(e).__name__})"
    with open(os.path.join(out, "check_local.log"), "w") as fh:
        fh.write(log)
    wall = time.time() - t0
    passed = "CHECK PASS" in log
    m = re.search(r"reoffer precompute: mode 2, tie_decay 0: ([0-9]+) of", log)
    off = "warm_rule '' changed 0 rows" in log
    bang = [ln for ln in log.splitlines() if "!!" in ln]
    say(f"check_local exit {p.returncode}, wall {wall:.1f} s, CHECK PASS {passed}, mode-2 rows {m.group(1) if m else None}, "
        f"warm_rule off {off}, '!!' lines {len(bang)}")
    for ln in bang[:10]:
        say("  !! " + ln.strip())
    for ln in log.splitlines():
        if re.search(r"CHECK|done:|events:|reoffer precompute|r3 rules|r3 new_user|yielded with the fallback|MODEL|wall", ln):
            say("  | " + ln.strip()[:220])
    go = passed and m is not None and int(m.group(1)) > 300000 and off and not bang and wall < 200
    say(("GO" if go else "NO-GO") + f": model_r4mode2.zip (wall {wall:.1f} s; GO = PASS, mode-2 rows > 300k, "
        "warm_rule off, no '!!', wall < 200 s)")
    return 0 if go else 2


if __name__ == "__main__":
    sys.exit(main())
