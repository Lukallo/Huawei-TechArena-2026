#!/usr/bin/env bash
# Runs detached: waits for run_mnl_tsf.sh, saves the new team CSV under its own name, writes a short summary.
set -u; cd "$(dirname "$0")"
until grep -q "MNL_TSF_DONE" ${OUT:-logs_pt2/mnl_tsf.out} 2>/dev/null; do sleep 120; done
if grep -q "wrote submission_team_greedy.csv" logs_pt2/team_greedy_tsn.log; then
  cp -p submission_team_greedy.csv submission_team_greedy_tsn.csv; head="finished $(date +%H:%M); upload submission_team_greedy_tsn.csv"
else
  head="FAILED $(date +%H:%M): team_greedy did not write a CSV; see logs_pt2/team_greedy_tsn.log"
fi
{
  echo "$head"
  grep -h "final_Rev\|done mnl" ${OUT:-logs_pt2/mnl_tsf.out}
  grep -h "mnl_tsf\|held-out\|team vs\|team weights" logs_pt2/team_greedy_tsn.log
} > logs_pt2/NIGHT_STATUS.txt
