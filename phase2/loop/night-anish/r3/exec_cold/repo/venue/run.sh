#!/usr/bin/env bash
# venue/run.sh RUNG DATA_DIR OUT_DIR [--round N] [--limit S] [--fast] [--detach [--restart]] [--no-check]
#                                    [--from SUB] [--feedback PATH] [--requests PATH]
# Builds a self-contained submission folder (bundle) for RUNG, then runs venue/check.sh on it (unless --no-check).
#   --round N     OUT_DIR is a PARENT folder; the bundle is OUT_DIR/R{N}_{rung}_{githash}_{HHMM} (UTC; _2, _3 ...
#                 if taken; the name is reserved atomically with mkdir, so two jobs never share one). The folder
#                 appears only once the build is complete (built as NAME.partial, BUILD.json last, then renamed).
#                 check.sh appends the bundle, its md5, rung, limit and result to $VENUE_WORK/scores.tsv.
#   RUNG: mask (DEFAULT) mnlclone r0 r1 r2 r3 r4 policy learn calibrate   (r3/r4: not ready, build r2)
#         diagnose ARGS...  runs venue/diagnose.py ARGS if this bundle has it
#   --value-col COL  mask / r2: maximise value x p, values from column COL of catalogue.parquet (or history)
#         r0lite = r0 with the python standard library only (Plan C: no polars/numpy at all)
#   --limit S     the round's time limit (default 60): check.sh gates on it
#   --fast        smaller/faster variant (r1: baseline; r2: k=20 candidates, 300 boosting rounds)
#   --detach      run inside tmux (or nohup) with a log and status file; survives an SSH drop.
#                 If that job is still running, the same command only prints attach/tail/status (it never
#                 kills it). Training is checkpointed in $VENUE_WORK/ckpt, so after a crash it resumes.
#   --restart     with --detach: kill the running job of this OUT_DIR and start again
#   --from SUB    policy / calibrate: reuse SUB's model files instead of training
#   --feedback P  mask: our released responses (parquet/csv/tsv file, glob, folder; comma-separated or repeated),
#                 BAKED into the bundle (masked.npz): the venue may not pass feedback at run time. calibrate: same.
#   --self LABEL  mask: OUR label in the feedback's agent column (default self). Refuses if no row carries it.
#   --own-only    mask: the feedback has no agent column and holds only our rows (else a missing column refuses)
#   --map M       mask: SRC=CANON column renames (agent,user_id,item_id,response,event) and event:WORD=accept|reject
#   --requests P  calibrate: the requests.jsonl of those rounds (file, glob or a folder searched recursively)
#
# venue/run.sh diagnose RESPONSES [--offers OURS.csv] [--model SUBDIR] [--requests P] [--data DIR] [--self NAME]
#                                 [--map venue_col=canonical] [--json OUT] [--refit-out DIR]
#   Round diagnostic on released responses (venue/diagnose.py): no-pick rate, user model (U1 MNL / U2 argmax /
#   U3 uniform), position effect, collision rule, best model family, noise floor, and the
#   POLICY line first (always mask: advisory, decision #46), then CANDIDATE lines. < 60 s at 100k requests. JSON: $VENUE_WORK/logs/diagnose.json
set -u
. "$(dirname "$0")/common.sh"
if [ "${1:-}" = diagnose ]; then   # the round-1 diagnostic (venue/diagnose.py), always with the read guard
  shift
  [ -f "$REPO/venue/diagnose.py" ] || { echo "diagnose not in this bundle (venue/diagnose.py missing)"; exit 2; }
  [ $# -ge 1 ] || { sed -n '26,30p' "$0"; exit 2; }
  T0=$(now)
  "$PY" "$REPO/venue/diagnose.py" --guard "$@" || { echo "== diagnose FAILED after $(since $T0)s"; exit 1; }
  echo "== diagnose: $(since $T0)s"
  exit 0
fi
[ $# -ge 3 ] || { sed -n '2,30p' "$0"; exit 2; }
RUNG="$1"; DATA="$2"; OUT="$3"; shift 3
LIMIT=60; FAST=""; DETACH=0; RESTART=0; CHECK=1; EXTRA=(); ROUND=""
ORIG=()
while [ $# -gt 0 ]; do
  case "$1" in
    --limit) LIMIT="$2"; ORIG+=("$1" "$2"); shift 2;;
    --round) ROUND="$2"; shift 2;;
    --fast) FAST="--fast"; ORIG+=("$1"); shift;;
    --detach) DETACH=1; shift;;
    --restart) RESTART=1; shift;;
    --no-check) CHECK=0; ORIG+=("$1"); shift;;
    --from|--feedback|--requests|--value-col|--self|--map) EXTRA+=("$1" "$2"); ORIG+=("$1" "$2"); shift 2;;
    --own-only) EXTRA+=("$1"); ORIG+=("$1"); shift;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
mkdir -p "$(dirname "$OUT")"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
# session / log / status key: readable basename + short hash of the absolute OUT path (a/r0 and b/r0 differ)
NAME="$(basename "$OUT")"; NAME="${NAME//[^A-Za-z0-9_-]/_}_$(printf %s "$OUT" | md5sum | cut -c1-6)"
if [ -n "$ROUND" ]; then
  case "$ROUND" in ''|*[!0-9]*) echo "--round wants a number, got '$ROUND'"; exit 2;; esac
  # detach key must not depend on the clock: round + rung + parent folder
  NAME="r${ROUND}_${RUNG}_$(printf %s "$OUT" | md5sum | cut -c1-6)"
  GH="$(head -c 64 "$REPO/VERSION" 2>/dev/null | awk '{print $1}')"
  [ -n "$GH" ] || GH="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)"
  PARENT="$OUT"; mkdir -p "$PARENT"
  BASE="$PARENT/R${ROUND}_${RUNG}_${GH:-nogit}_$(date -u +%H%M)"
fi
reserve_name() {   # atomic: mkdir of a HIDDEN marker .NAME.reserved succeeds for exactly one job. The bundle name
  # itself only appears when the build renames NAME.partial -> NAME after BUILD.json, so `ls -td R1_mask_*` never
  # sees a folder that a (detached) build is still filling. build.py / r0_stdlib.py remove the marker when they end.
  local k=2 cand="$BASE"
  until [ ! -e "$cand" ] && [ ! -e "$cand.partial" ] && mkdir "$(dirname "$cand")/.$(basename "$cand").reserved" 2>/dev/null
  do cand="${BASE}_$k"; k=$((k + 1)); done
  OUT="$cand"; RESERVED="$(dirname "$cand")/.$(basename "$cand").reserved"
  echo "bundle name: $(basename "$OUT")  (rung $RUNG; the folder appears when the build is complete)"
}
RESERVED=""

# CPU sharing: other venue builds/checks running now -> split the cores (unless N_THREADS was given)
OTHERS=$(pgrep -f "venue/(build|check)\.py" 2>/dev/null | wc -l)
if [ "${OTHERS:-0}" -gt 0 ]; then
  if [ -z "${VENUE_THREADS_SET:-}" ]; then
    N_THREADS=$(( $(ncores) / (OTHERS + 1) )); [ "$N_THREADS" -ge 1 ] || N_THREADS=1
    set_threads "$N_THREADS"
    echo "!! $OTHERS other venue build/check process(es) running: using N_THREADS=$N_THREADS of $(ncores) cores (set N_THREADS to override)"
  else
    echo "!! $OTHERS other venue build/check process(es) running and N_THREADS=$N_THREADS was set by you: cores may be oversubscribed"
  fi
fi

if [ $DETACH = 1 ]; then
  LOG="$WORK/logs/run_$NAME.log"; ST="$WORK/logs/run_$NAME.status"; SES="venue_$NAME"
  hint() {
    if command -v tmux >/dev/null 2>&1; then echo "  attach: tmux attach -t $SES     (leave it again: Ctrl-b d)"
    else echo "  (no tmux: running under nohup; follow it with the log below)"; fi
    echo "  log:    tail -f $LOG"
    echo "  status: cat $ST      (RUNNING / DONE exit=0 / FAILED exit=N)"
  }
  alive=0
  if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$SES" 2>/dev/null; then alive=1; fi
  if [ $alive = 0 ] && grep -q '^RUNNING' "$ST" 2>/dev/null; then
    pid=$(sed -n 's/.* pid \([0-9]*\).*/\1/p' "$ST")
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then alive=1
    else echo "note: status said RUNNING but no session/process is alive (stale); starting again"; fi
  fi
  if [ $alive = 1 ] && [ $RESTART = 0 ]; then
    echo "already running ($(cat "$ST" 2>/dev/null)): NOT touched. To kill it and start over add --restart."
    hint; exit 0
  fi
  if [ $alive = 1 ]; then
    echo "--restart: stopping the running job"
    tmux kill-session -t "$SES" 2>/dev/null
    pid=$(sed -n 's/.* pid \([0-9]*\).*/\1/p' "$ST" 2>/dev/null)
    [ -n "$pid" ] && kill -- -"$pid" 2>/dev/null
  fi
  [ -n "$ROUND" ] && reserve_name
  ORIG=("$RUNG" "$DATA" "$OUT" "${ORIG[@]}")
  ENVS="VENUE_WORK=$(printf %q "$WORK") PY=$(printf %q "$PY") VENUE_PY=$(printf %q "${VENUE_PY:-}") N_THREADS=$N_THREADS"
  CMD="cd $(printf %q "$PWD") && env $ENVS bash $(printf %q "$REPO/venue/run.sh")$(printf ' %q' "${ORIG[@]}")"
  CMD="$CMD > $(printf %q "$LOG") 2>&1; rc=\$?; [ \$rc = 0 ] && echo \"DONE exit=0 \$(date -u +%H:%M:%S)\" > $(printf %q "$ST") || echo \"FAILED exit=\$rc \$(date -u +%H:%M:%S)\" > $(printf %q "$ST")"
  if command -v tmux >/dev/null 2>&1; then
    echo "RUNNING since $(date -u +%H:%M:%S) session $SES" > "$ST"
    tmux new-session -d -s "$SES" "bash -c $(printf %q "$CMD")"
    echo "detached in tmux session $SES"
  else
    nohup setsid bash -c "$CMD" > /dev/null 2>&1 < /dev/null &
    echo "RUNNING since $(date -u +%H:%M:%S) pid $!" > "$ST"
    echo "detached with nohup (pid $!)"
  fi
  hint; exit 0
fi

[ -n "$ROUND" ] && [ -n "${BASE:-}" ] && reserve_name
T0=$(now)
if [ "$RUNG" = r0lite ]; then   # stdlib-only path: no build.py / check.py (they need polars + numpy)
  "$PY" "$REPO/venue/r0_stdlib.py" build "$DATA" "$OUT" --limit "$LIMIT" || { [ -n "$RESERVED" ] && rmdir "$RESERVED" 2>/dev/null; exit 1; }
  [ $CHECK = 1 ] && { "$PY" "$REPO/venue/r0_stdlib.py" check "$OUT" --data "$DATA" --limit "$LIMIT" || exit 1; }
  echo "== run r0lite: total $(since $T0)s -> $OUT"; exit 0
fi
echo "== run $RUNG: data $DATA -> $OUT (limit ${LIMIT}s ${FAST}) PY=$PY N_THREADS=$N_THREADS"
"$PY" "$REPO/venue/build.py" "$RUNG" "$DATA" "$OUT" --limit "$LIMIT" $FAST "${EXTRA[@]}" || {
  [ -n "$RESERVED" ] && rmdir "$RESERVED" 2>/dev/null   # the name --round reserved (build.py normally removes it)
  echo "== run $RUNG: BUILD FAILED after $(since $T0)s (the previous $OUT, if any, is unchanged)"; exit 1; }
echo "== run $RUNG: built in $(since $T0)s"
if [ $CHECK = 1 ]; then
  bash "$REPO/venue/check.sh" "$OUT" --limit "$LIMIT" || exit 1
fi
echo "== run $RUNG: total $(since $T0)s -> $OUT"
