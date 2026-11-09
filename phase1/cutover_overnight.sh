#!/usr/bin/env bash
# Stop run_pt2_overnight.sh once its K20 config (needed by the second family wave) is done, then mark it done so the
# queued nets job starts. svd55 and the warm-feature nets for K18/K24 are worth less than the combined-feature nets.
set -u; cd "$(dirname "$0")"
until grep -q "done warm_k20" logs_pt2/overnight.out 2>/dev/null; do sleep 60; done
kill_tree () {  # $1 = pid (cygwin); children first
  for c in $(ps -ef | awk -v pp="$1" '$4 == pp {print $3}'); do kill_tree "$c"; done
  kill "$1" 2>/dev/null
}
for p in $(ps -ef | grep "run_pt2_overnight.sh" | grep -v grep | awk '{print $3}'); do kill_tree "$p"; done
sleep 5
echo "cut over after warm_k20 $(date +%H:%M): svd55 and K18/K24 warm nets skipped" >> logs_pt2/overnight.out
echo "OVERNIGHT_DONE $(date +%H:%M)" >> logs_pt2/overnight.out
