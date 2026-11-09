#!/usr/bin/env bash
# venue/run.sh RUNG DATA_DIR OUT_DIR [--limit S] [--fast] [--detach] [--no-check] [--from SUB]
#                                    [--feedback PATH] [--requests PATH]
# Builds a self-contained submission folder OUT_DIR for RUNG, then runs venue/check.sh on it (unless --no-check).
#   RUNG: r0 r1 r2 r3 r4 policy learn calibrate   (r3/r4 are not ready: they build r2 and say so)
#   --limit S     the round's time limit (default 60): check.sh gates on it
#   --fast        smaller/faster variant (r1: baseline; r2: k=20 candidates, 300 boosting rounds)
#   --detach      run inside tmux (or nohup) with a log and status file; survives an SSH drop.
#                 Training is checkpointed in $VENUE_WORK/ckpt, so re-running the same command resumes.
#   --from SUB    policy / calibrate: reuse SUB/model.pkl instead of training
#   --feedback P  calibrate: released responses (parquet file, glob or folder), e.g. mk/released/us
#   --requests P  calibrate: the requests.jsonl of those rounds (file, glob or a folder searched recursively)
set -u
. "$(dirname "$0")/common.sh"
[ $# -ge 3 ] || { sed -n '2,13p' "$0"; exit 2; }
RUNG="$1"; DATA="$2"; OUT="$3"; shift 3
LIMIT=60; FAST=""; DETACH=0; CHECK=1; EXTRA=()
ORIG=("$RUNG" "$DATA" "$OUT")
while [ $# -gt 0 ]; do
  case "$1" in
    --limit) LIMIT="$2"; ORIG+=("$1" "$2"); shift 2;;
    --fast) FAST="--fast"; ORIG+=("$1"); shift;;
    --detach) DETACH=1; shift;;
    --no-check) CHECK=0; ORIG+=("$1"); shift;;
    --from|--feedback|--requests) EXTRA+=("$1" "$2"); ORIG+=("$1" "$2"); shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
mkdir -p "$(dirname "$OUT")"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
NAME="$(basename "$OUT")"; NAME="${NAME//[^A-Za-z0-9_-]/_}"

if [ $DETACH = 1 ]; then
  LOG="$WORK/logs/run_$NAME.log"; ST="$WORK/logs/run_$NAME.status"
  ENVS="VENUE_WORK=$(printf %q "$WORK") PY=$(printf %q "$PY") VENUE_PY=$(printf %q "${VENUE_PY:-}") N_THREADS=$N_THREADS"
  CMD="cd $(printf %q "$PWD") && env $ENVS bash $(printf %q "$REPO/venue/run.sh")$(printf ' %q' "${ORIG[@]}")"
  CMD="$CMD > $(printf %q "$LOG") 2>&1; rc=\$?; [ \$rc = 0 ] && echo \"DONE exit=0 \$(date -u +%H:%M:%S)\" > $(printf %q "$ST") || echo \"FAILED exit=\$rc \$(date -u +%H:%M:%S)\" > $(printf %q "$ST")"
  echo "RUNNING since $(date -u +%H:%M:%S)" > "$ST"
  if command -v tmux >/dev/null 2>&1; then
    tmux kill-session -t "venue_$NAME" 2>/dev/null
    tmux new-session -d -s "venue_$NAME" "bash -c $(printf %q "$CMD")"
    echo "detached in tmux session venue_$NAME"
    echo "  attach: tmux attach -t venue_$NAME     (leave it again: Ctrl-b d)"
  else
    nohup setsid bash -c "$CMD" > /dev/null 2>&1 < /dev/null &
    echo "detached with nohup (pid $!)"
  fi
  echo "  log:    tail -f $LOG"
  echo "  status: cat $ST      (RUNNING / DONE exit=0 / FAILED exit=N)"
  exit 0
fi

T0=$(now)
echo "== run $RUNG: data $DATA -> $OUT (limit ${LIMIT}s ${FAST}) PY=$PY N_THREADS=$N_THREADS"
"$PY" "$REPO/venue/build.py" "$RUNG" "$DATA" "$OUT" --limit "$LIMIT" $FAST "${EXTRA[@]}" || {
  echo "== run $RUNG: BUILD FAILED after $(since $T0)s (the previous $OUT, if any, is unchanged)"; exit 1; }
echo "== run $RUNG: built in $(since $T0)s"
if [ $CHECK = 1 ]; then
  bash "$REPO/venue/check.sh" "$OUT" --limit "$LIMIT" || exit 1
fi
echo "== run $RUNG: total $(since $T0)s -> $OUT"
