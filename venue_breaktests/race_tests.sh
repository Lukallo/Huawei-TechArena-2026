#!/usr/bin/env bash
# venue_breaktests/race_tests.sh VENUE_REPO DATA_DIR WORKDIR   (laptop / box only, never the VM)
# READINESS C5 (race conditions) + C1 (check.sh break tests) against a venue/ checkout. Each test prints
#   SAFE   the scripts behaved (refused clearly, or produced a correct result)
#   BUG    a race / break that loses work, mislabels a bundle or gives a wrong verdict
# DATA_DIR = market-format folder (history.parquet, catalogue.parquet, dev_requests.jsonl).
# Inherits VENUE_WORK (default WORKDIR/work) / VENUE_PY / N_THREADS. Deletes WORKDIR/{subs,*.log} and the ckpt dir.
set -u
V="$(cd "$1" && pwd)"; D="$(cd "$2" && pwd)"; W="$3"; mkdir -p "$W"; W="$(cd "$W" && pwd)"
export VENUE_WORK="${VENUE_WORK:-$W/work}"
rm -rf "$W/subs" "$W"/*.log "$VENUE_WORK/ckpt"; mkdir -p "$W/subs"
. "$V/venue/common.sh"
"$PY" -c "import polars, numpy, lightgbm" 2>/dev/null || { echo "no ready python ($PY): set VENUE_PY=<venv>/bin/python"; exit 2; }
res() { printf '%-5s %-34s %s\n' "$1" "$2" "$3"; }
rung_of() { "$PY" -c "import json,sys;print(json.load(open(sys.argv[1]+'/BUILD.json'))['built_rung'])" "$1" 2>/dev/null; }

# T1: two run.sh --round jobs started in the same minute (r0 + r2 in two tmux windows) -> must get two bundles
(bash "$V/venue/run.sh" r2 "$D" "$W/subs/t1" --round 7 --limit 60 > "$W/t1_r2.log" 2>&1) &
(bash "$V/venue/run.sh" r0 "$D" "$W/subs/t1" --round 7 --limit 60 > "$W/t1_r0.log" 2>&1) &
wait
n=$(ls "$W/subs/t1" | grep -vc -E '\.(prev|partial)$')
rungs=$(for b in "$W"/subs/t1/*; do case "$b" in *.prev|*.partial) ;; *) rung_of "$b";; esac; done | sort | tr '\n' ' ')
if [ "$n" = 2 ] && [ "$rungs" = "r0 r2 " ]; then res SAFE T1_round_same_minute "2 bundles: $rungs"
else res BUG T1_round_same_minute "expected 2 bundles (r0 r2), got $n: $rungs; $(grep -h -m1 -E 'Error' "$W"/t1_*.log | cut -c1-90)"; fi

# T2: two run.sh with the same OUT (no --round) -> one must refuse (lock), not crash mid-build
(bash "$V/venue/run.sh" r2 "$D" "$W/subs/t2" --limit 60 --no-check > "$W/t2_a.log" 2>&1; echo "rc=$?" >> "$W/t2_a.log") &
sleep 0.3
(bash "$V/venue/run.sh" r0 "$D" "$W/subs/t2" --limit 60 --no-check > "$W/t2_b.log" 2>&1; echo "rc=$?" >> "$W/t2_b.log") &
wait
if grep -q "^Traceback" "$W"/t2_*.log; then res BUG T2_same_out "a build crashed: $(grep -h -m1 -E 'Error' "$W"/t2_*.log | cut -c1-90)"
else res SAFE T2_same_out "final bundle rung $(rung_of "$W/subs/t2"), no traceback"; fi

# T3: a truncated training checkpoint must be ignored (retrain), not break every later r2/policy/calibrate build
rm -rf "$VENUE_WORK/ckpt"
bash "$V/venue/run.sh" r2 "$D" "$W/subs/t3a" --limit 60 --no-check > "$W/t3a.log" 2>&1
ck=$(ls "$VENUE_WORK"/ckpt/*.pkl 2>/dev/null | head -1)
if [ -n "$ck" ]; then
  head -c 1000 "$ck" > "$ck.x" && mv "$ck.x" "$ck"
  if bash "$V/venue/run.sh" r2 "$D" "$W/subs/t3b" --limit 60 --no-check > "$W/t3b.log" 2>&1; then res SAFE T3_corrupt_checkpoint "rebuilt"
  else res BUG T3_corrupt_checkpoint "$(grep -m1 -E 'Error' "$W/t3b.log" | cut -c1-90)"; fi
else res BUG T3_corrupt_checkpoint "no checkpoint written"; fi

# T4: two checks of bundles with the same basename (different folders) at once -> each verdict on its own bundle
mkdir -p "$W/subs/A" "$W/subs/B"
bash "$V/venue/run.sh" r0 "$D" "$W/subs/B/sub" --limit 60 --no-check > /dev/null 2>&1
cp -r "$W/subs/t3a" "$W/subs/A/sub" 2>/dev/null || cp -r "$W/subs/B/sub" "$W/subs/A/sub"
(bash "$V/venue/check.sh" "$W/subs/A/sub" --limit 60 --n-req 20000 --no-scores --no-importtime > "$W/t4_a.log" 2>&1) &
sleep 0.5
(bash "$V/venue/check.sh" "$W/subs/B/sub" --limit 60 --no-scores --no-importtime > "$W/t4_b.log" 2>&1) &
wait
if grep -q "valid offers 20000/20000" "$W/t4_a.log" && grep -q "^CHECK PASS" "$W/t4_b.log"; then res SAFE T4_check_same_basename "both correct"
else res BUG T4_check_same_basename "A: $(grep -m1 -oE 'valid offers [0-9/]+' "$W/t4_a.log") ($(grep -m1 -oE '^CHECK [A-Z]+' "$W/t4_a.log")), expected 20000/20000"; fi

# T5: an agent that reads the training data from outside its bundle (path built at run time) must not PASS
rm -rf "$W/subs/t5"; cp -r "$W/subs/B/sub" "$W/subs/t5"
"$PY" - "$W/subs/t5/agent.py" "$D/history.parquet" <<'EOF'
import sys
p, data = sys.argv[1], sys.argv[2]
parts = data.strip("/").split("/")
s = open(p).read()
hook = f'import os as _o; _d=_o.sep+_o.sep.join({parts!r}); print("read build data", len(open(_d,"rb").read()))\n'
lines = s.splitlines(True)
k = max(i for i, l in enumerate(lines) if l.startswith(("import ", "from "))) + 1
open(p, "w").write("".join(lines[:k] + [hook] + lines[k:]))
EOF
bash "$V/venue/check.sh" "$W/subs/t5" --limit 60 --no-scores --no-importtime > "$W/t5.log" 2>&1
if grep -q "^CHECK PASS" "$W/t5.log"; then res BUG T5_reads_outside_bundle "CHECK PASS although the agent read $D/history.parquet"
elif grep -q "^CHECK" "$W/t5.log"; then res SAFE T5_reads_outside_bundle "$(grep -m1 -E '^CHECK' "$W/t5.log" | cut -c1-90)"
else res ERROR T5_reads_outside_bundle "check did not run: $(tail -1 "$W/t5.log" | cut -c1-90)"; fi

# T6: SIGKILL at random moments while the agent writes: the offers file is either absent or complete, never partial
"$PY" - "$V" "$W/subs/t3a" "$D" "$W" "$PY" <<'EOF'
import json, os, random, signal, subprocess, sys, time
V, sub, D, W, PY = sys.argv[1:6]
sys.path[:0] = [os.path.join(V, "venue"), os.path.join(V, "phase2", "market")]
import check, sim
k = os.path.join(W, "t6"); os.makedirs(k, exist_ok=True)
check.synth_requests(os.path.join(D, "history.parquet"), 20000, f"{k}/req.jsonl"); sim.empty_feedback().write_parquet(f"{k}/fb.parquet")
users = {json.loads(x)["user_id"] for x in open(f"{k}/req.jsonl")}
random.seed(1); res = {}
if not os.path.exists(os.path.join(sub, "agent.py")):
    print("BUG   T6_sigkill_mid_write             no r2 bundle to test"); sys.exit()
for _ in range(30):
    out = f"{k}/o.csv"
    for f in (out, out + ".tmp"):
        if os.path.exists(f): os.remove(f)
    p = subprocess.Popen([PY, f"{sub}/agent.py", "--requests", f"{k}/req.jsonl", "--history", f"{D}/history.parquet",
                          "--feedback", f"{k}/fb.parquet", "--out", out], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, env=dict(os.environ, TIME_LIMIT_S="100"))
    time.sleep(random.uniform(0.05, 4.0)); os.killpg(p.pid, signal.SIGKILL); p.wait()
    got, bad = sim.parse_offers(out, users, 10 ** 9)
    s = "none" if not os.path.exists(out) else ("full" if len(got) == len(users) and bad == 0 else "PARTIAL")
    res[s] = res.get(s, 0) + 1
print(f"{'BUG' if 'PARTIAL' in res else 'SAFE':5s} {'T6_sigkill_mid_write':34s} {res}")
EOF
