#!/usr/bin/env bash
# box6 action loop: every 60 s, hand NEW GitHub instructions addressed to box6/osprey to the live OpenCode session
# via `opencode run --session <current> --auto`. The shell can only observe; this loop makes the agent act.
cd "$(git rev-parse --show-toplevel)" || exit 1
mkdir -p box/logs
STATE=box/logs/box6_auto_seen
LOCK=box/logs/box6_auto.lock
exec 9>"$LOCK"; flock -n 9 || exit 0

# current top-level session in this project (newest updated)
SID=$(opencode api get /api/session 2>/dev/null | .venv/bin/python -c '
import json, os, sys
try:
    d = json.load(sys.stdin).get("data", [])
except Exception:
    sys.exit()
repo = os.getcwd()
s = [x for x in d if x.get("location", {}).get("directory") == repo and not x.get("parentID")]
s.sort(key=lambda x: x.get("time", {}).get("updated", 0), reverse=True)
print(s[0]["id"] if s else "")
')
[ -z "$SID" ] && SID=$(opencode session list 2>/dev/null | head -1 | awk '{print $1}')
[ -n "$SID" ] && echo "$SID" > box/logs/box6_auto_session

if [ ! -f "$STATE" ]; then
  LAST=$(git show origin/claude-dev:box/MESSAGES.md 2>/dev/null | awk -F'|' 'NF>2 && $2 ~ /(→|->).*(box6|osprey)/ && $2 !~ /osprey/ {n=NR} END{print n+0}')
  N=$(git show origin/claude-dev:box/MESSAGES.md 2>/dev/null | wc -l)
  echo $(( LAST > 0 ? LAST - 1 : N )) > "$STATE"
fi

while :; do
  git fetch -q origin claude-dev main 2>/dev/null || true
  N=$(git show origin/claude-dev:box/MESSAGES.md 2>/dev/null | wc -l)
  SEEN=$(cat "$STATE" 2>/dev/null || echo 0)
  [ "$N" -lt "$SEEN" ] && SEEN=0
  if [ "$N" -gt "$SEEN" ]; then
    while IFS= read -r LINE; do
      HDR=$(printf '%s' "$LINE" | cut -d'|' -f2)
      printf '%s' "$HDR" | grep -qiE '(→|->).*(box6|osprey)' || continue
      printf '%s' "$HDR" | grep -qiE '^ *osprey' && continue
      TS=$(date -u +%Y%m%dT%H%M%SZ)
      PROMPT="AUTO-DISPATCH from box6_auto.sh (GitHub lane). You are box6/osprey on box6. Read box/OSPREY.md and the latest box/MESSAGES.md. Execute this instruction now: ${LINE} . If this is the R136 lane, the current concrete task is the twin v6 / RecSim-style generator calibration (see the 00:57 and 01:08 messages); start it. Post results to box/MESSAGES.md, commit/push with rebase, never upload to the leaderboard, never touch other branches. If blocked, post a status line. Work autonomously until done."
      nohup opencode run --session "$SID" --auto --title "box6 auto $TS" "$PROMPT" > "box/logs/box6_auto_${TS}.out" 2>&1 &
      echo "$TS dispatched: $LINE" >> box/logs/box6_auto.log
    done < <(git show origin/claude-dev:box/MESSAGES.md 2>/dev/null | tail -n +$((SEEN + 1)) | tail -20)
    echo "$N" > "$STATE"
  fi
  sleep 60
done
