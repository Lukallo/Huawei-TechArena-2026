#!/usr/bin/env bash
# box3 AUTO-BUNDLER loop: one pass every 30 min (Marsellus 02:16); results in box/work/autob/{last_line.txt,pending_rows.tsv,pass_*.log}
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
while true; do
  t=$(date -u +%H%M); git pull -q --rebase origin claude-dev 2>/dev/null
  timeout 1700 python box/autobundle.py > box/work/autob/pass_$t.log 2>&1
  sleep $((1800 - $(date -u +%s) % 1800))
done
