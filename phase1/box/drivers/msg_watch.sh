#!/usr/bin/env bash
# Message watcher: every 60 s, fetch claude-dev and print NEW box/MESSAGES.md lines addressed to ME (or to all), plus
# new candidate/gate commits if WATCH_ALL=1. Run it under Claude Code's Monitor tool so the agent wakes on each new
# line instead of polling:   ME=box3 bash box/drivers/msg_watch.sh
# ME = box1..box6 | magpie | laptop. One output line per new message; silent otherwise. No commits, no API quota.
cd "$(git rev-parse --show-toplevel)" || exit 1
ME=${ME:?set ME=boxN|magpie|laptop}; INT=${INT:-60}
seen=$(git show origin/claude-dev:box/MESSAGES.md 2>/dev/null | wc -l)
while :; do
  git fetch -q --no-write-fetch-head origin claude-dev 2>/dev/null
  txt=$(git show origin/claude-dev:box/MESSAGES.md 2>/dev/null); n=$(printf '%s\n' "$txt" | wc -l)
  if [ "$n" -gt "$seen" ]; then
    printf '%s\n' "$txt" | tail -n $((n - seen)) | grep -E "^[0-9]{4}-" | while IFS= read -r l; do
      hdr=$(printf '%s' "$l" | cut -d'|' -f2)
      if printf '%s' "$hdr" | grep -qiE "(→|->).*\b($ME|all)\b" && ! printf '%s' "$hdr" | grep -qiE "^ *($ME)\b"; then
        echo "MSG $l"
      elif [ "${WATCH_ALL:-0}" = 1 ]; then
        echo "FYI $l"
      fi
    done
    seen=$n
  fi
  sleep "$INT"
done
