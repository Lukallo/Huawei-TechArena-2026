#!/usr/bin/env bash
# Semi-live leaderboard on main: every 15 min, fetch the portal leaderboard (auth header in ~/.lb_auth, one line,
# e.g. "Cookie: ..." copied from the browser; never committed) and, if any score changed, commit
# leaderboard/live.md + leaderboard/history.csv to main. Uses its own worktree of main (../lb_main), so the claude-dev
# checkout is untouched. Run: nohup bash box/drivers/leaderboard.sh > box/logs/leaderboard.out 2>&1 &
cd "$(git rev-parse --show-toplevel)"; ROOT=$PWD; PY=$ROOT/.venv/bin/python; [ -x "$PY" ] || PY=python; WT=$ROOT/../lb_main
[ -f ~/.lb_auth ] || { echo "missing ~/.lb_auth (one header line from the browser)"; exit 1; }
git fetch -q origin main
[ -d "$WT" ] || git worktree add -q --detach "$WT" origin/main
while :; do
  git -C "$WT" fetch -q origin main && git -C "$WT" checkout -q --detach origin/main
  out=$($PY "$ROOT/tools/leaderboard.py" --out "$WT/leaderboard" 2>&1); echo "$(date +%T) $out"
  if echo "$out" | grep -q "^CHANGED"; then
    git -C "$WT" add leaderboard && git -C "$WT" commit -qm "leaderboard: $(date -u +%F' '%H:%M) UTC ($(echo "$out" | grep -o '[0-9]* teams moved'))"
    for i in 1 2 3; do git -C "$WT" pull -q --rebase origin main && git -C "$WT" push -q origin HEAD:main && break; sleep 10; done
  fi
  if echo "$out" | grep -qi "401\|403\|404\|HTTP Error"; then echo "auth expired? refresh ~/.lb_auth"; fi
  sleep 900
done
