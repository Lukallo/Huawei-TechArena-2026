#!/usr/bin/env bash
# box6: 60-second GitHub work poll. Every check is uploaded as box-status/box6_poll.json (visible on GitHub)
# and, when the worktree is clean, box/BOX6_POLL.md is committed/pushed to claude-dev.
cd "$(git rev-parse --show-toplevel)" || exit 1
mkdir -p box/logs
N=0
while :; do
  N=$((N+1))
  TS=$(date -u +'%Y-%m-%d %H:%M UTC')
  git fetch -q origin claude-dev main 2>/dev/null || true
  OQ=$(git show origin/claude-dev:box/QUEUE.md 2>/dev/null | grep -cE '^## JOB-[A-Za-z0-9_-]+ .*\[OPEN\]' || true)
  OM=$(git show origin/main:agent-exchange/BOX_JOBS.md 2>/dev/null | grep -cE '^## JOB-[A-Za-z0-9_-]+ .*\[OPEN\]' || true)
  LAST=$(git show origin/claude-dev:box/MESSAGES.md 2>/dev/null | awk -F'|' 'NF>2 && $2 ~ /(→|->).*(box6|osprey|all)/ {last=$0} END{print last}' | tr '\n' ' ' | cut -c1-500)
  NEXT=$(( $(date +%s) + 60 ))
  {
    echo "# box6 poll status"
    echo
    echo "- **Last check:** $TS"
    echo "- **Interval:** 60 s (checks); tracked heartbeat committed every 5 checks"
    echo "- **Open jobs:** claude-dev QUEUE $OQ, main BOX_JOBS $OM"
    echo "- **Last message addressed to box6/osprey/all:** $LAST"
    echo "- **Local full log:** \`box/logs/box6_jobs.log\` (gitignored)"
    echo "- **Next check (approx):** $(date -u -d @$NEXT +%H:%M:%S) UTC"
    echo "- **Live countdown:** \`box/logs/box6_countdown.txt\` (updated every second; \`watch -n1 cat box/logs/box6_countdown.txt\`)"
    echo "- **Live heartbeat:** GitHub release \`box-status\`, asset \`box6_poll.json\` (overwritten every check)"
    echo
    echo "## Recent checks"
    tail -12 box/logs/box6_jobs.log 2>/dev/null | sed 's/^/- /'
  } > box/BOX6_POLL.md
  .venv/bin/python - "$TS" "$OQ" "$OM" "$LAST" "$NEXT" <<'PY' > box/logs/box6_poll.json
import json, sys, time
ts, oq, om, last, nxt = sys.argv[1:6]
json.dump({"box": "box6", "t": int(time.time()), "utc": ts, "interval_s": 60,
           "next_check_epoch": int(nxt), "open_queue": int(oq or 0), "open_main": int(om or 0), "last_addressed": last}, sys.stdout)
PY
  .venv/bin/python box/ghrel.py upload box-status box/logs/box6_poll.json >/dev/null 2>&1 || echo "$TS poll upload failed" >> box/logs/box6_poll.err
  {
    echo "== $TS"
    echo "-- box/QUEUE.md [OPEN] jobs"
    git show origin/claude-dev:box/QUEUE.md 2>/dev/null | grep -nE '^## JOB-[A-Za-z0-9_-]+ .*\[OPEN\]' || true
    echo "-- agent-exchange/BOX_JOBS.md [OPEN] jobs"
    git show origin/main:agent-exchange/BOX_JOBS.md 2>/dev/null | grep -nE '^## JOB-[A-Za-z0-9_-]+ .*\[OPEN\]' || true
    echo "-- last 5 addressed messages"
    git show origin/claude-dev:box/MESSAGES.md 2>/dev/null | grep -E '\|.*(→|->).*\b(box6|osprey|all)\b' | tail -5
  } >> box/logs/box6_jobs.log
  git add box/BOX6_POLL.md
  if [ $((N % 5)) -eq 0 ] && ! git diff --cached --quiet; then
    if [ -z "$(git status --porcelain --untracked-files=no | grep -v 'box/BOX6_POLL.md')" ]; then
      git commit -q -m "box6 poll heartbeat $TS" || true
      git pull --rebase -q origin claude-dev >/dev/null 2>&1 && git push -q origin claude-dev >/dev/null 2>&1 || true
    fi
  fi
  for i in $(seq 60 -1 1); do
    now=$(date +%s); at=$((now + i))
    {
      echo "box6 poll countdown — $(date -u +"%H:%M:%S UTC")"
      echo "Next instruction check in ${i}s (at $(date -u -d @$at +"%H:%M:%S UTC"))"
      echo "Open jobs: claude-dev $OQ, main $OM"
      echo "Last check: $TS"
      MW=$(ps -u $(whoami) -o pid,args | awk '$2=="bash" && $3=="box/drivers/msg_watch.sh" {print $1; exit}'); BC=$(ps -u $(whoami) -o pid,args | awk '$2=="bash" && $3=="box/drivers/status_beacon.sh" {print $1; exit}'); echo "Watchers: msg_watch PID ${MW:-?}, beacon PID ${BC:-?}"
      echo "This file is updated every second: box/logs/box6_countdown.txt"
    } > box/logs/box6_countdown.txt
    sleep 1
  done
done
