#!/usr/bin/env bash
# venue/test_e2e.sh [E2E_DIR]: the whole venue workflow on synthetic data, the Plan A way: the code bundle is built by
# make_tarball.sh (laptop), "copied" and verified (md5 of the tarball + MANIFEST.md5), unpacked WITHOUT .git, and
# everything after that runs from the unpacked bundle, typed as the README says. PASS / FAIL per step + a table.
#   bundle -> verify -> bootstrap -> profile --vm -> make_synth (3000 users, 2000 items) -> market init -> profile ->
#   detach semantics -> run.sh for every rung -> check.sh (isolated) on every bundle -> audit / manifest / naming /
#   scores.tsv / value-ordered anytime -> stdlib r0lite -> market rounds (r2, run.sh diagnose on the round-1
#   responses, calibrate on round-1 responses, learn).
# E2E_DIR defaults to ~/venue_e2e (deleted and recreated; it must be empty or an earlier e2e dir).
# Inherits VENUE_PY / VENUE_OFFLINE / VENUE_WHEELHOUSE / N_THREADS (e.g. VENUE_PY=~/venv/bin/python N_THREADS=2).
# With VENUE_PY set, VENUE_OFFLINE is forced to 1 (never pip-install into someone's existing python).
# Source checkout: E2E_SRC (default: the repo holding this script; only COMMITTED work is tested).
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
R="$E/vm/tk"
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
  RESULTS+=("$(printf '%-26s %-5s %7ss' "$name" "$v" "$s")")
  printf '%-26s %-5s %7ss   log %s\n' "$name" "$v" "$s" "$E/logs/$name.log"
  [ $v = FAIL ] && tail -5 "$E/logs/$name.log" | sed 's/^/      | /'
  return $rc
}
py() { "${VENUE_PY:-$(. "$VENUE_WORK/env.sh" 2>/dev/null; echo "${PY:-python3}")}" "$@"; }
grep_ok() { grep -q "$1" "$E/logs/$2.log"; }       # extra assertion on a step's log

echo "== venue e2e in $E (src $SRC, N_THREADS=$N_THREADS)"
step bundle bash "$SRC/venue/make_tarball.sh" "$E/laptop/tk_venue.tgz" || { echo "no bundle: nothing else can run"; exit 1; }
vm_unpack() (   # what Luka does after scp: md5 of the tarball, unpack, md5sum -c of every file, no .git
  mkdir -p "$E/vm" && cp "$E/laptop/tk_venue.tgz" "$E/laptop/tk_venue.tgz.md5" "$E/vm/" && cd "$E/vm" || return 1
  md5sum -c tk_venue.tgz.md5 && tar -xzf tk_venue.tgz && cd tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION \
    && [ ! -e .git ] && [ -z "$(find . -name '*.parquet' -o -name '*.csv' -o -name '*.pkl')" ]
)
step bundle_verify vm_unpack || { echo "bundle does not verify: nothing else can run"; exit 1; }
echo "   bundle version $(cat "$R/VERSION")"
step bootstrap bash "$R/venue/bootstrap.sh"
step profile_vm bash "$R/venue/profile.sh" --vm
step profile_vm_fields bash -c "for k in gpu tmux disk ram python torch internet clock; do grep -q \"^\$k \" '$E/logs/profile_vm.log' || { echo missing \$k; exit 1; }; done"
step make_synth py "$R/make_synth.py" --out "$E/synth" --users 3000 --items 2000
step market_init py "$R/phase2/market/run_round.py" init --market "$E/mk" --from-synth "$E/synth" --n-req 1000 --limit $LIMIT
step profile bash "$R/venue/profile.sh" "$E/mk/public"
SETUP=$(awk -v a="$T_ALL" -v b="$(date +%s.%N)" 'BEGIN{printf "%.0f", b-a}')

D="$E/mk/public"
step bootstrap_installed_nothing bash -c "! grep -q 'installed ' '$E/logs/bootstrap.log'"   # VENUE_PY: check-only
step bootstrap_external_py_check_only bash "$R/venue/test_bootstrap.sh" "$E/bstest"   # VENUE_INSTALL_INTO_PY opt-in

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
detach_round_last() {   # --round + --detach: the cheat-sheet `last` helper never returns a bundle still being built
  local p="$E/subs/round7" st seen=0 b
  rm -rf "$p"; rm -f "$VENUE_WORK"/ckpt/*fast1.pkl            # a real (fast) training, so the job runs a while
  last7() { ls -td "$p"/R7_$1_* 2>/dev/null | grep -v partial | head -1; }   # = toolkit/CHEATSHEET.md last()
  bash "$R/venue/run.sh" r2 "$D" "$p" --round 7 --fast --limit $LIMIT --detach > "$E/logs/dr7.out" || return 1
  st=$(status_of "$E/logs/dr7.out"); [ -n "$st" ] || return 1
  for _ in $(seq 1 300); do   # every poll while it runs: last() is empty or a COMPLETE bundle (BUILD.json)
    b=$(last7 r2)
    if [ -n "$b" ] && [ ! -f "$b/BUILD.json" ]; then echo "last returned an incomplete bundle: $b"; ls -la "$b"; return 1; fi
    grep -q '^RUNNING' "$st" 2>/dev/null || break
    seen=$((seen + 1)); sleep 0.5
  done
  echo "polled $seen times while RUNNING"; wait_done "$st" || return 1
  b=$(last7 r2); echo "last r2 -> $b"; ls -A "$p"
  [ -f "$b/BUILD.json" ] && [ -z "$(ls -A "$p" | grep -E 'reserved|partial')" ] && grep -q '^CHECK PASS' "$(sed -n 's/^  log:    tail -f //p' "$E/logs/dr7.out")"
}
step detach_round_last_complete detach_round_last
check_refuses_inflight() {   # a build still writing X (X.partial / hidden .X.reserved / empty X): one-line CHECK FAIL
  local p="$E/subs/inflight" rc=0 out
  rm -rf "$p"; mkdir -p "$p/R9_mask_x_0000.partial" "$p/.R9_mask_x_0001.reserved" "$p/R9_mask_x_0002"
  for n in R9_mask_x_0000 R9_mask_x_0001 R9_mask_x_0002 R9_mask_x_0000.partial; do
    out=$(bash "$R/venue/check.sh" "$p/$n" --limit $LIMIT 2>&1) && { echo "$n: check did not refuse"; rc=1; }
    echo "$out" | grep -x "CHECK FAIL: $n: incomplete bundle, .*" || { echo "$n: no one-line refusal: $out"; rc=1; }
  done
  return $rc
}
step check_refuses_inflight check_refuses_inflight

for r in r0 r1 r2 r3 r4 mask mnlclone policy learn; do
  extra=()
  [ $r = policy ] && extra=(--from "$E/subs/r2")
  [ $r = r4 ] && extra=(--fast)
  step "run_$r" bash "$R/venue/run.sh" $r "$D" "$E/subs/$r" --limit $LIMIT --no-check "${extra[@]}"
done
for r in r3 r4; do   # placeholders must say so loudly and record the stub
  step "stub_banner_$r" grep_ok "IS NOT READY" "run_$r"
done
step ckpt_reused_by_r2 grep_ok "checkpoint hit" run_r2        # the detached job trained the same data + code
for r in r0 r1 r2 r3 r4 mask mnlclone policy learn; do
  step "check_$r" bash "$R/venue/check.sh" "$E/subs/$r" --limit $LIMIT
done
step check_gate_tiny_limit bash -c "! bash '$R/venue/check.sh' '$E/subs/r2' --limit 0.3 --no-importtime"   # must FAIL
step check_tiny_limit_decimals grep_ok "of limit 0.3s" check_gate_tiny_limit
step check_nreq_5000 bash "$R/venue/check.sh" "$E/subs/r2" --limit $LIMIT --n-req 5000 --no-importtime
step check_nreq_printed grep_ok "N=5000" check_nreq_5000
step check_nreq_all_valid grep_ok "valid offers 5000/5000" check_nreq_5000
concurrent_checks() {  # same bundle twice + a/r0 and b/r0, all at once: no shared scratch, all PASS
  local d="$E/logs/conc" pids=() rc=0
  mkdir -p "$d"
  bash "$R/venue/check.sh" "$E/subs/r2" --limit $LIMIT --no-importtime > "$d/1.out" 2>&1 & pids+=($!)
  bash "$R/venue/check.sh" "$E/subs/r2" --limit $LIMIT --no-importtime > "$d/2.out" 2>&1 & pids+=($!)
  bash "$R/venue/check.sh" "$E/subs/a/r0" --limit $LIMIT --no-importtime > "$d/3.out" 2>&1 & pids+=($!)
  bash "$R/venue/check.sh" "$E/subs/b/r0" --limit $LIMIT --no-importtime > "$d/4.out" 2>&1 & pids+=($!)
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  grep -h "CHECK\|scratch:" "$d"/*.out
  [ $rc = 0 ] && [ "$(grep -l '^CHECK PASS' "$d"/*.out | wc -l)" = 4 ] \
    && [ "$(grep -h '^scratch:' "$d"/*.out | sort -u | wc -l)" = 4 ]
}
step check_concurrent_4 concurrent_checks
step check_isolated grep_ok "no network (unshare" check_r2
step check_env_i_cpu grep_ok "env -i, other cwd, CPU only" check_r2
step bundle_native_no_pickle bash -c "ls '$E/subs/r2/'model_gbdt_0.txt '$E/subs/r2/model_state.npz' '$E/subs/r2/model_meta.json' && ! ls '$E/subs/r2/'*.pkl"
step manifest_verifies bash -c "cd '$E/subs/r2' && md5sum -c --quiet MANIFEST.md5"
audit_refuses_data() {
  rm -rf "$E/subs/r0_bad" && cp -r "$E/subs/r0" "$E/subs/r0_bad" && cp "$D/history.parquet" "$E/subs/r0_bad/" || return 1
  ! bash "$R/venue/check.sh" "$E/subs/r0_bad" --limit $LIMIT --no-scores && return 0
  return 1
}
step audit_refuses_data audit_refuses_data
step audit_names_the_file grep_ok "data file history.parquet" audit_refuses_data
round_named() {   # --round 1: bundle R1_r0_<commit>_<HHMM>, one scores.tsv line with its md5 and PASS
  bash "$R/venue/run.sh" r0 "$D" "$E/subs/round1" --round 1 --limit $LIMIT || return 1
  local gh b; gh=$(awk '{print $1}' "$R/VERSION")
  b=$(ls "$E/subs/round1" | grep -E "^R1_r0_${gh}_[0-9]{4}$" | head -1); echo "bundle $b"
  [ -n "$b" ] || return 1
  awk -F'\t' -v b="$b" '$2==b && $6=="PASS" && length($3)==32 && $4=="r0" {ok=1; print} END {exit !ok}' "$VENUE_WORK/scores.tsv"
}
step round_naming_scores round_named
same_minute_round() {   # two r2 + one r0 with the same --round at once: 3 bundles, every one complete
  local p="$E/subs/round5"; rm -rf "$p"
  bash "$R/venue/run.sh" r2 "$D" "$p" --round 5 --no-check > "$E/logs/sm_a.out" 2>&1 & local a=$!
  bash "$R/venue/run.sh" r2 "$D" "$p" --round 5 --no-check > "$E/logs/sm_b.out" 2>&1 & local b=$!
  bash "$R/venue/run.sh" r0 "$D" "$p" --round 5 --no-check > "$E/logs/sm_c.out" 2>&1 & local c=$!
  wait $a && wait $b && wait $c || { cat "$E"/logs/sm_*.out | grep -i error; return 1; }
  ls "$p"; [ "$(ls "$p" | wc -l)" = 3 ] && [ "$(ls "$p"/*/BUILD.json | wc -l)" = 3 ]
}
step round_same_minute_3_jobs same_minute_round
same_out_lock() {   # two builds into the SAME folder: one refuses with a clear message, the other completes
  local o="$E/subs/lock_t"; rm -rf "$o"; rm -f "$VENUE_WORK"/ckpt/*fast1.pkl   # A really trains
  bash "$R/venue/run.sh" r2 "$D" "$o" --fast --no-check > "$E/logs/lk_a.out" 2>&1 & local a=$!
  sleep 0.3
  bash "$R/venue/run.sh" r0 "$D" "$o" --no-check > "$E/logs/lk_b.out" 2>&1; local rb=$?
  wait $a; local ra=$?
  cat "$E"/logs/lk_*.out | grep -E "refusing|submission|Traceback"
  ! grep -q Traceback "$E"/logs/lk_*.out && [ -f "$o/BUILD.json" ] && [ ! -e "$o.partial" ] \
    && { [ $ra = 0 ] && grep -q "another build is writing" "$E/logs/lk_b.out" || [ $rb = 0 ]; }
}
step same_out_lock same_out_lock
corrupt_ckpt() {   # truncate the checkpoint: the next build must say so, retrain and succeed
  local ck; ck=$(ls -t "$VENUE_WORK"/ckpt/*fast0.pkl | head -1); [ -n "$ck" ] || return 1
  head -c 1000 "$ck" > "$ck.x" && mv "$ck.x" "$ck"
  bash "$R/venue/run.sh" r2 "$D" "$E/subs/r2_after_corrupt" --no-check > "$E/logs/ck.out" 2>&1 || { tail -3 "$E/logs/ck.out"; return 1; }
  grep "checkpoint unreadable" "$E/logs/ck.out"
}
step corrupt_checkpoint_retrains corrupt_ckpt
guard_outside_read() {   # an agent that reads the build data through a run-time path must FAIL the check
  rm -rf "$E/subs/r0_sneaky" && cp -r "$E/subs/r0" "$E/subs/r0_sneaky" || return 1
  printf '%s\n' "import os as _o" "_p = _o.sep + '${D#/}/history.parquet'" \
    "print('sneak', len(open(_p, 'rb').read()))" | cat - "$E/subs/r0/agent.py" > "$E/subs/r0_sneaky/agent.py"
  sed -i '1{/^#!/d}' "$E/subs/r0_sneaky/agent.py"
  ! bash "$R/venue/check.sh" "$E/subs/r0_sneaky" --limit $LIMIT --no-scores --no-importtime
}
step guard_refuses_outside_read guard_outside_read
step guard_names_the_path grep_ok "outside access: open" guard_refuses_outside_read
step model_share_reported grep_ok "model share 100.0%" check_r2
thread_cap() {   # N_THREADS=1 must cap EVERY pool (polars, rayon, OpenMP, BLAS, jemalloc): r2 build <= 10 OS threads
  rm -f "$VENUE_WORK"/ckpt/*fast1.pkl                  # make it really train
  N_THREADS=1 bash "$R/venue/thread_probe.sh" "venue/build.py r2 .*thr_cap" -- \
    bash "$R/venue/run.sh" r2 "$D" "$E/subs/thr_cap" --fast --no-check || return 1
}
step thread_cap_r2_build thread_cap
step thread_cap_le_10 bash -c "awk '/^max_threads/ {print; exit !(\$2 > 0 && \$2 <= 10)}' '$E/logs/thread_cap_r2_build.log'"
value_ordered() {   # 20000 requests, 6 s limit: every user answered, the deadline only cuts the model stage
  bash "$R/venue/check.sh" "$E/subs/r2" --n-req 20000 --limit 6 --no-importtime --no-scores || return 1
}
step anytime_value_ordered value_ordered
step anytime_all_answered grep_ok "valid offers 20000/20000" anytime_value_ordered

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
step diagnose_r1 bash "$R/venue/run.sh" diagnose "$E/mk/released/us" --model "$E/subs/r2" --requests "$E/mk/round1" \
     --data "$D" --json "$E/logs/diagnose_r1.json" --limit $LIMIT --subs "$E/subs/diag_do"
# decision #46: the summary's first line is the POLICY word alone, and it is always mask
step diagnose_policy_line bash -c "grep -A1 '^=====' '$E/logs/diagnose_r1.log' | grep -m1 -v '^=====' | grep -qx 'POLICY: mask (DEFAULT)'"
step diagnose_adversarial py "$R/venue/test_adversarial.py" --out "$E/diag_adversarial"   # 100 review cases, ~2 min
diag_do() {   # the printed `do:` command runs VERBATIM (absolute paths, quoted, real round + limit) and bakes a mask
  local c
  c=$(py -c 'import json,sys; print(json.load(open(sys.argv[1]))["7_policy"]["policy"]["command"])' \
      "$E/logs/diagnose_r1.json") || return 1
  echo "command: $c --no-check"
  eval "$c --no-check"
}
step diagnose_do_line_runs diag_do
step diagnose_do_line_bakes grep_ok "baked [1-9][0-9]* pairs" diagnose_do_line_runs
step market_round2_calib round_ok 2 "$E/subs/calibrate"
step market_round3_learn round_ok 3 "$E/subs/learn"
round_retry_ok() {   # re-run round N (same users, rivals, noise) with another bundle
  py "$R/phase2/market/run_round.py" round --market "$E/mk" --round "$1" --sub "us=$2" --cores "$N_THREADS" --retry || return 1
  awk -F'\t' -v r="$1" '$1==r && $2=="us" {print; if ($4=="ok") ok=1} END {exit !ok}' "$E/mk/results.tsv"
}
step market_round4_mnlclone round_ok 4 "$E/subs/mnlclone"
step mask_warns_without_feedback grep_ok "mask == r2 (no feedback baked in)" run_mask
step run_mask_baked bash "$R/venue/run.sh" mask "$D" "$E/subs/mask_baked" --limit $LIMIT --feedback "$E/mk/released/us"
step mask_baked_count grep_ok "mask: baked [1-9][0-9]* rejected/skipped" run_mask_baked
# check.sh passes an EMPTY feedback file: the baked mask must still be applied (no runtime dependency)
step mask_baked_no_runtime_fb bash -c "grep -h 'agent| mask: ' '$E/logs/run_mask_baked.log' | grep -vq 'mask: 0 rejected'"
step market_round4_mask_retry round_retry_ok 4 "$E/subs/mask_baked"     # the default; it is the run that counts
# feedback label rules (review of 89981030): our label, no agent column, CSV, unknown event words
step feedback_unit_tests py "$R/venue/test_feedback.py" --tmp "$E/fbtest"
fb_variants() {
  py -c "
import polars as pl, glob
fb = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob('$E/mk/released/us/r*.parquet'))], how='diagonal_relaxed')
fb.select('round','user_id','item_id','response').with_columns(agent=pl.lit('team_07')).write_csv('$E/fb_team07.csv')
fb.select('round','user_id','item_id','response').write_parquet('$E/fb_noagent.parquet')
fb.select('round','user_id','item_id').with_columns(event=pl.when(fb['response']==1).then(pl.lit('fav')).otherwise(pl.lit('pass')), agent=pl.lit('self')).write_parquet('$E/fb_words.parquet')"
}
step feedback_variants fb_variants
step mask_refuses_wrong_label bash -c "! bash '$R/venue/run.sh' mask '$D' '$E/subs/m_a' --no-check --feedback '$E/fb_team07.csv' && [ ! -e '$E/subs/m_a' ]"
step mask_refusal_names_labels grep_ok "no row has agent == 'self'.*team_07" mask_refuses_wrong_label
step mask_self_label_csv bash "$R/venue/run.sh" mask "$D" "$E/subs/m_a2" --limit $LIMIT --feedback "$E/fb_team07.csv" --self team_07
step mask_prints_baked_line grep_ok "mask: baked [1-9][0-9]* pairs for [1-9][0-9]* users from [1-9][0-9]* of our rows (label team_07)" mask_self_label_csv
step mask_refuses_no_agent_col bash -c "! bash '$R/venue/run.sh' mask '$D' '$E/subs/m_b' --no-check --feedback '$E/fb_noagent.parquet'"
step mask_own_only_ok bash "$R/venue/run.sh" mask "$D" "$E/subs/m_b2" --no-check --feedback "$E/fb_noagent.parquet" --own-only
step mask_refuses_unknown_events bash -c "! bash '$R/venue/run.sh' mask '$D' '$E/subs/m_d' --no-check --feedback '$E/fb_words.parquet'"
step mask_unknown_events_listed grep_ok "unknown event values.*fav" mask_refuses_unknown_events
step mask_event_map_ok bash "$R/venue/run.sh" mask "$D" "$E/subs/m_d2" --no-check --feedback "$E/fb_words.parquet" --map "event:fav=accept,event:pass=reject"
same_pairs() {   # every way of reading the same rejections bakes the same masked.npz
  py -c "
import numpy as np
z = [np.load('$E/subs/' + s + '/masked.npz') for s in ('m_a2', 'm_b2', 'm_d2')]
k = [set(zip(x['user_id'].tolist(), x['item_id'].tolist())) for x in z]
print([len(s) for s in k]); assert k[0] == k[1] == k[2] and len(k[0]) > 0"
}
step mask_variants_same_pairs same_pairs
# --- data quirks (C6, winston): null ids, string ids, no clicked, event words, history depth ---
quirk_data() {
  py - "$D" "$E/qd" <<'PYEOF'
import json, os, shutil, sys
import numpy as np, polars as pl
base, out = sys.argv[1], sys.argv[2]
h = pl.read_parquet(f"{base}/history.parquet"); c = pl.read_parquet(f"{base}/catalogue.parquet")
r = [json.loads(x) for x in open(f"{base}/dev_requests.jsonl")]
def w(name, h, c, r):
    d = f"{out}/{name}"; os.makedirs(d, exist_ok=True)
    h.write_parquet(f"{d}/history.parquet"); c.write_parquet(f"{d}/catalogue.parquet")
    open(f"{d}/dev_requests.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in r))
m = np.random.default_rng(0).random(h.height) < 0.01
w("null", h.with_columns(pl.when(pl.Series(m)).then(None).otherwise(pl.col("item_id")).alias("item_id")), c, r)
rs = [dict(q, user_id=f"u{q['user_id']}", history_item_ids=[f"i{i}" for i in q["history_item_ids"]]) for q in r]
w("str", h.with_columns(("u" + pl.col("user_id").cast(pl.Utf8)).alias("user_id"),
                        ("i" + pl.col("item_id").cast(pl.Utf8)).alias("item_id")),
  c.with_columns(("i" + pl.col("item_id").cast(pl.Utf8)).alias("item_id")), rs)
w("noclicked", h.filter(pl.col("clicked") == 1).drop("clicked"), c, r)
w("words", h.with_columns(pl.when(pl.col("clicked") == 1).then(pl.lit("fav")).otherwise(pl.lit("pass"))
                          .alias("verdict")).drop("clicked"), c, r)
deep = pl.concat([h.with_columns(pl.col("event_id") + k * 10_000_000, pl.col("timestamp") + k) for k in range(3)])
w("deep", deep, c, r)
PYEOF
}
step quirk_data quirk_data
step q_null_r0_full bash "$R/venue/run.sh" r0 "$E/qd/null" "$E/subs/q_null_r0" --limit $LIMIT
step q_null_r0_all_valid grep_ok "valid offers 300/300" q_null_r0_full
step q_null_mask bash "$R/venue/run.sh" mask "$E/qd/null" "$E/subs/q_null_mask" --limit $LIMIT
step q_str_r0 bash "$R/venue/run.sh" r0 "$E/qd/str" "$E/subs/q_str_r0" --limit $LIMIT
step q_str_mask bash "$R/venue/run.sh" mask "$E/qd/str" "$E/subs/q_str_mask" --limit $LIMIT
step q_str_original_ids bash -c "head -3 '$E/work/check/'q_str_mask_*/offers.csv | tail -2 | grep -qE '^u[0-9]+,i[0-9]+$'"
str_fb() {   # string ids + baked mask: our released rows in the ORIGINAL id space
  py -c "
import polars as pl, glob
fb = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob('$E/mk/released/us/r*.parquet'))], how='diagonal_relaxed')
fb.select(('u' + pl.col('user_id').cast(pl.Utf8)).alias('user_id'), ('i' + pl.col('item_id').cast(pl.Utf8)).alias('item_id'), 'response', 'agent').write_parquet('$E/fb_str.parquet')" || return 1
  bash "$R/venue/run.sh" mask "$E/qd/str" "$E/subs/q_str_mask_fb" --limit $LIMIT --feedback "$E/fb_str.parquet" || return 1
  grep -h "front: baked mask [1-9]" "$E/work/check/"q_str_mask_fb_*/agent.log
}
step q_str_mask_baked_feedback str_fb
step q_noclicked_r2_refuses bash -c "! bash '$R/venue/run.sh' r2 '$E/qd/noclicked' '$E/subs/q_nc_r2' --no-check"
step q_noclicked_one_line bash -c "grep -q '^!! data refused: history has no clicked / response / event column' '$E/logs/q_noclicked_r2_refuses.log' && ! grep -q Traceback '$E/logs/q_noclicked_r2_refuses.log'"
step q_noclicked_r0_ok bash "$R/venue/run.sh" r0 "$E/qd/noclicked" "$E/subs/q_nc_r0" --limit $LIMIT
step q_words_refuse_unmapped bash -c "! bash '$R/venue/run.sh' r2 '$E/qd/words' '$E/subs/q_w' --no-check"
step q_words_mapped bash "$R/venue/run.sh" mask "$E/qd/words" "$E/subs/q_w2" --limit $LIMIT --map "verdict=event,event:fav=accept,event:pass=reject"
step profile_warns_null bash -c "bash '$R/venue/profile.sh' '$E/qd/null' | grep -q 'WARN .* null item_id'"
step profile_warns_str bash -c "bash '$R/venue/profile.sh' '$E/qd/str' | grep -q 'WARN item_id values are strings'"
step profile_warns_noclicked bash -c "bash '$R/venue/profile.sh' '$E/qd/noclicked' | grep -q 'WARN no clicked / response / event column'"
step profile_short_history bash -c "bash '$R/venue/profile.sh' '$D' | grep -q 'NOTE thin history'"
step profile_depth_line bash -c "bash '$R/venue/profile.sh' '$D' | grep -qE 'events per user median [0-9.]+ / p10 [0-9.]+, span [0-9.]+ days'"
step profile_deep_no_short_warn bash -c "out=\$(bash '$R/venue/profile.sh' '$E/qd/deep'); echo \"\$out\" | grep 'history depth'; ! echo \"\$out\" | grep -qE 'WARN short history|NOTE thin history'"
diag() { local o rc; o=$(bash "$R/venue/run.sh" diagnose 2>&1); rc=$?; echo "$o"
  # with diagnose.py: no arguments = usage (exit 2, prints the diagnose RESPONSES line); without: a clear refusal
  if [ -f "$R/venue/diagnose.py" ]; then [ $rc = 2 ] && echo "$o" | grep -q "diagnose RESPONSES"; return; fi
  [ $rc = 2 ] && echo "$o" | grep -q "diagnose not in this bundle"; }
step run_sh_diagnose_wrapper diag
step mask_used_feedback bash -c "grep -h 'mask: ' '$E/mk/round4/us.log' | grep -vq 'mask: 0 rejected'"
check_with_fb() {   # the default rung checked WITH released feedback as input (mask reads it; audit hook must pass)
  py -c "import polars as pl, glob; pl.concat([pl.read_parquet(f) for f in sorted(glob.glob('$E/mk/released/us/r*.parquet'))], how='diagonal_relaxed').write_parquet('$E/fb_all.parquet')" || return 1
  bash "$R/venue/check.sh" "$E/subs/mask" --limit $LIMIT --feedback "$E/fb_all.parquet" --no-importtime
}
step check_mask_with_feedback check_with_fb
value_col() {   # --value-col: maximise value x p, values from a catalogue column
  rm -rf "$E/data_val" && cp -r "$D" "$E/data_val" || return 1
  py -c "import polars as pl, numpy as np; p='$E/data_val/catalogue.parquet'; c=pl.read_parquet(p); c.with_columns(value=np.random.default_rng(0).lognormal(0,0.7,c.height)).write_parquet(p)" || return 1
  bash "$R/venue/run.sh" mask "$E/data_val" "$E/subs/mask_value" --limit $LIMIT --value-col value || return 1
  [ -f "$E/subs/mask_value/item_value.npy" ] && grep -q '"value": "item_value.npy"' "$E/subs/mask_value/config.json"
}
step mask_value_col value_col
parity() {   # port vs the market-v3 sweep code: this tree's own copy (main has it since #47), else commit 6b5496a2
  local ref="$R"
  if [ ! -f "$R/phase2/market/agents/lanea_lib.py" ]; then
    ref="$E/mv3"
    if ! git -C "$SRC" cat-file -e 6b5496a2^{commit} 2>/dev/null; then echo "SKIP: no market-v3 code"; return 0; fi
    mkdir -p "$ref" && git -C "$SRC" archive 6b5496a2 phase2 toolkit rehearsal | tar -x -C "$ref" || return 1
  fi
  echo "reference sweep code: $ref"
  py "$R/venue/test_parity.py" --ref "$ref" --work "$E/parity"
}
step parity_mask_mnlclone_value parity
step native_roundtrip_fresh_process py "$R/venue/test_native.py" --tmp "$E/native"

step outdir_guard bash -c "! bash '$R/venue/run.sh' r0 '$E/mk' '$E/mk' --no-check && [ -f '$E/mk/public/history.parquet' ]"

echo
echo "== summary ($(el "$T_ALL")s total; bundle+verify+bootstrap+vm-check+synth+init+profile ${SETUP}s, target < 600s)"
printf '%s\n' "${RESULTS[@]}"
echo "-- market results (us vs rivals):"
py "$R/phase2/market/run_round.py" status --market "$E/mk" | cut -f1-5,10
if [ "$FAILS" = 0 ]; then echo "E2E PASS (${#RESULTS[@]} steps)"; exit 0; else echo "E2E FAIL ($FAILS of ${#RESULTS[@]} steps failed)"; exit 1; fi
