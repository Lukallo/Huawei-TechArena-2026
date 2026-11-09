#!/usr/bin/env bash
# venue/test_e2e.sh [E2E_DIR]: the whole venue workflow on synthetic data, from a FRESH clone, typed exactly as the
# README says. Prints PASS / FAIL per step and a table; exit 0 iff every step passed.
#   clone -> bootstrap -> make_synth (3000 users, 2000 items) -> market init -> profile -> run.sh for every rung ->
#   check.sh on every submission -> --detach build -> market rounds (r2, then calibrate on round-1 responses, then
#   learn) -> tarball (Plan B) build + r0 from the unpacked tarball.
# E2E_DIR defaults to ~/venue_e2e (deleted and recreated; it must be empty or an earlier e2e dir).
# Inherits VENUE_PY / VENUE_OFFLINE / VENUE_WHEELHOUSE / N_THREADS (e.g. VENUE_PY=~/venv/bin/python N_THREADS=2).
# With VENUE_PY set, VENUE_OFFLINE is forced to 1 (never pip-install into someone's existing python).
# Source of the clone: E2E_SRC (default: the repo holding this script; only COMMITTED work is tested).
set -u
SRC="${E2E_SRC:-$(cd "$(dirname "$0")/.." && pwd)}"
E="${1:-$HOME/venue_e2e}"
mkdir -p "$E"
E="$(cd "$E" && pwd)"
if [ -n "$(ls -A "$E")" ] && [ ! -f "$E/.venue_e2e" ]; then echo "$E is not empty and not an e2e dir: refusing"; exit 2; fi
rm -rf "${E:?}"/* "$E/.venue_e2e"; touch "$E/.venue_e2e"; mkdir -p "$E/logs"
export VENUE_WORK="$E/work"
# an externally supplied python (VENUE_PY) is NEVER installed into, wheelhouse or not: bootstrap runs check-only
[ -n "${VENUE_PY:-}" ] && export VENUE_OFFLINE=1
export N_THREADS="${N_THREADS:-2}"
R="$E/repo"
LIMIT=60
RESULTS=()
FAILS=0
T_ALL=$(date +%s.%N)
el() { awk -v a="$1" -v b="$(date +%s.%N)" 'BEGIN{printf "%.1f", b-a}'; }

# step NAME CMD...: run, log to $E/logs/NAME.log, record PASS/FAIL + wall time
step() {
  local name="$1"; shift
  local t; t=$(date +%s.%N)
  "$@" > "$E/logs/$name.log" 2>&1
  local rc=$? s; s=$(el "$t")
  local v=PASS; [ $rc = 0 ] || { v=FAIL; FAILS=$((FAILS + 1)); }
  RESULTS+=("$(printf '%-22s %-5s %7ss' "$name" "$v" "$s")")
  printf '%-22s %-5s %7ss   log %s\n' "$name" "$v" "$s" "$E/logs/$name.log"
  [ $v = FAIL ] && tail -5 "$E/logs/$name.log" | sed 's/^/      | /'
  return $rc
}
py() { "${VENUE_PY:-$(. "$VENUE_WORK/env.sh" 2>/dev/null; echo "${PY:-python3}")}" "$@"; }
grep_ok() { grep -q "$1" "$E/logs/$2.log"; }       # extra assertion on a step's log

echo "== venue e2e in $E (src $SRC, N_THREADS=$N_THREADS)"
step clone git clone -q "$SRC" "$R" || { echo "clone failed: nothing else can run"; exit 1; }
echo "   commit $(git -C "$R" log -1 --format='%h %s')"
step bootstrap bash "$R/venue/bootstrap.sh"
step make_synth py "$R/make_synth.py" --out "$E/synth" --users 3000 --items 2000
step market_init py "$R/phase2/market/run_round.py" init --market "$E/mk" --from-synth "$E/synth" --n-req 1000 --limit $LIMIT
step profile bash "$R/venue/profile.sh" "$E/mk/public"
SETUP=$(awk -v a="$T_ALL" -v b="$(date +%s.%N)" 'BEGIN{printf "%.0f", b-a}')

D="$E/mk/public"
step bootstrap_installed_nothing bash -c "! grep -q 'installed ' '$E/logs/bootstrap.log'"   # VENUE_PY: check-only

# --- detach semantics (run BEFORE r2 trains, so the detached job really trains and is still running) ---
status_of() { sed -n 's/^  status: cat \(.*\.status\) .*/\1/p' "$1"; }
wait_done() {  # STATUS_FILE: wait for DONE (0) / FAILED (1), max 10 min
  for _ in $(seq 1 300); do
    grep -q "^DONE" "$1" 2>/dev/null && return 0
    grep -q "^FAILED" "$1" 2>/dev/null && { cat "$1"; return 1; }
    sleep 2
  done
  return 1
}
detach_semantics() {
  local o="$E/subs/r2_detached" st
  bash "$R/venue/run.sh" r2 "$D" "$o" --limit $LIMIT --detach > "$E/logs/detach_1.out" || return 1
  st=$(status_of "$E/logs/detach_1.out"); echo "status file $st"; [ -n "$st" ] || return 1
  # same command while running: must NOT kill it
  bash "$R/venue/run.sh" r2 "$D" "$o" --limit $LIMIT --detach > "$E/logs/detach_2.out" || return 1
  cat "$E/logs/detach_2.out"
  if grep -q "^DONE" "$st"; then echo "note: job finished before the re-run (box too fast); re-run test inconclusive"
  else grep -q "already running" "$E/logs/detach_2.out" || { echo "re-run did not report 'already running'"; return 1; }; fi
  # --restart: kills and starts again, must still end DONE
  bash "$R/venue/run.sh" r2 "$D" "$o" --limit $LIMIT --detach --restart > "$E/logs/detach_3.out" || return 1
  cat "$E/logs/detach_3.out"
  wait_done "$st"
}
step detach_rerun_restart detach_semantics
detach_collision() {  # a/r0 and b/r0 must get different sessions / logs / status files
  bash "$R/venue/run.sh" r0 "$D" "$E/subs/a/r0" --limit $LIMIT --detach > "$E/logs/coll_a.out" || return 1
  bash "$R/venue/run.sh" r0 "$D" "$E/subs/b/r0" --limit $LIMIT --detach > "$E/logs/coll_b.out" || return 1
  local sa sb; sa=$(status_of "$E/logs/coll_a.out"); sb=$(status_of "$E/logs/coll_b.out")
  echo "a: $sa"; echo "b: $sb"
  [ -n "$sa" ] && [ "$sa" != "$sb" ] || return 1
  wait_done "$sa" && wait_done "$sb" && [ -f "$E/subs/a/r0/agent.py" ] && [ -f "$E/subs/b/r0/agent.py" ]
}
step detach_no_collision detach_collision

for r in r0 r1 r2 r3 r4 policy learn; do
  extra=()
  [ $r = policy ] && extra=(--from "$E/subs/r2")
  [ $r = r4 ] && extra=(--fast)
  step "run_$r" bash "$R/venue/run.sh" $r "$D" "$E/subs/$r" --limit $LIMIT --no-check "${extra[@]}"
done
for r in r3 r4; do   # placeholders must say so loudly and record the stub
  step "stub_banner_$r" grep_ok "IS NOT READY" "run_$r"
done
step ckpt_reused_by_r2 grep_ok "checkpoint hit" run_r2        # the detached job trained the same data + code
for r in r0 r1 r2 r3 r4 policy learn; do
  step "check_$r" bash "$R/venue/check.sh" "$E/subs/$r" --limit $LIMIT
done
step check_gate_tiny_limit bash -c "! bash '$R/venue/check.sh' '$E/subs/r2' --limit 0.3 --no-importtime"   # must FAIL
step check_tiny_limit_decimals grep_ok "of limit 0.3s" check_gate_tiny_limit
step check_nreq_5000 bash "$R/venue/check.sh" "$E/subs/r2" --limit $LIMIT --n-req 5000 --no-importtime
step check_nreq_printed grep_ok "N=5000" check_nreq_5000
step check_nreq_all_valid grep_ok "valid offers 5000/5000" check_nreq_5000

# --- Plan C: stdlib only (python -I -S: no site-packages at all) ---
SYSPY="$(command -v python3)"
step r0lite_build "$SYSPY" -I -S "$R/venue/r0_stdlib.py" build "$D" "$E/subs/r0lite" --limit $LIMIT
step r0lite_check "$SYSPY" -I -S "$R/venue/r0_stdlib.py" check "$E/subs/r0lite" --data "$D" --limit $LIMIT
step r0lite_via_run_sh bash "$R/venue/run.sh" r0lite "$D" "$E/subs/r0lite2" --limit $LIMIT

round_ok() {   # round N SUB: run a market round and require status ok for us
  py "$R/phase2/market/run_round.py" round --market "$E/mk" --round "$1" --sub "us=$2" --cores "$N_THREADS" || return 1
  awk -F'\t' -v r="$1" '$1==r && $2=="us" {print; if ($4=="ok") ok=1} END {exit !ok}' "$E/mk/results.tsv"
}
step market_round1_r2 round_ok 1 "$E/subs/r2"
step run_calibrate bash "$R/venue/run.sh" calibrate "$D" "$E/subs/calibrate" --limit $LIMIT --from "$E/subs/r2" \
     --feedback "$E/mk/released/us" --requests "$E/mk"
step market_round2_calib round_ok 2 "$E/subs/calibrate"
step market_round3_learn round_ok 3 "$E/subs/learn"

step outdir_guard bash -c "! bash '$R/venue/run.sh' r0 '$E/mk' '$E/mk' --no-check && [ -f '$E/mk/public/history.parquet' ]"

tar_r0() {
  bash "$R/venue/make_tarball.sh" "$E/tk_venue.tgz" || return 1
  local kb; kb=$(du -k "$E/tk_venue.tgz" | cut -f1)
  [ "$kb" -lt 20000 ] || { echo "tarball too big: ${kb} KB"; return 1; }
  mkdir -p "$E/planb" && tar -xzf "$E/tk_venue.tgz" -C "$E/planb" || return 1
  bash "$E/planb/tk/venue/run.sh" r0 "$D" "$E/subs/r0_planb" --limit $LIMIT
}
step tarball_planb tar_r0

echo
echo "== summary ($(el "$T_ALL")s total; clone+bootstrap+synth+init+profile ${SETUP}s, target < 600s)"
printf '%s\n' "${RESULTS[@]}"
echo "-- market results (us vs rivals):"
py "$R/phase2/market/run_round.py" status --market "$E/mk" | cut -f1-5,10
if [ "$FAILS" = 0 ]; then echo "E2E PASS (${#RESULTS[@]} steps)"; exit 0; else echo "E2E FAIL ($FAILS of ${#RESULTS[@]} steps failed)"; exit 1; fi
