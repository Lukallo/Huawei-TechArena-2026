#!/usr/bin/env bash
# Round 6 shared RAM gate. Source it from every driver:  . r6_ramgate.sh  (state and logs in logs_r6/)
#   run    NAME LOG PEAK_GB cmd...   foreground, waits for budget, retries once
#   run_bg NAME LOG PEAK_GB cmd...   same, in the background (use `wait` to join)
# A job starts only when free RAM >= PEAK_GB + HEADROOM (1.5 GB). Launches from all agents are serialised by a mkdir
# lock, and each launch holds the lock for RAMP seconds so the next check sees the new job's memory.
# A job whose .done marker exists is skipped (never rerun finished work).
R6="/c/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026/logs_r6"
HEADROOM=${HEADROOM:-1.5}; RAMP=${RAMP:-120}
PY="${PY:-$HOME/.venvs/techarena/Scripts/python.exe}"
mkdir -p "$R6/done"
free_gb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d '\r'; }
ramlog_start() {  # one logger per machine; writes free GB every 60 s
  if [ -f "$R6/ramlog.pid" ] && kill -0 "$(cat "$R6/ramlog.pid")" 2>/dev/null; then return; fi
  ( while :; do echo "$(date '+%m-%d %T') $(free_gb)" >> "$R6/ram.log"; sleep 60; done ) &
  echo $! > "$R6/ramlog.pid"
}
wait_budget() {  # $1 = peak GB of the job about to start
  local need; need=$(awk "BEGIN{print $1 + $HEADROOM}")
  while :; do
    if mkdir "$R6/launch.lock" 2>/dev/null; then
      local f; f=$(free_gb)
      awk "BEGIN{exit !($f >= $need)}" && return 0
      rmdir "$R6/launch.lock"; echo "$(date +%T) waiting: need $need GB, free $f GB"
    fi
    sleep 60
  done
}
release_after_ramp() { ( sleep "$RAMP"; rmdir "$R6/launch.lock" 2>/dev/null ) & }
run() {
  local name=$1 log=$2 peak=$3; shift 3
  [ -f "$R6/done/$name" ] && { echo "$(date +%T) skip $name (done)"; return 0; }
  ramlog_start
  for attempt in 1 2; do
    wait_budget "$peak"; echo "$(date +%T) start $name (attempt $attempt, peak ${peak} GB, free $(free_gb) GB)"
    release_after_ramp
    if env "$@" > "$log" 2>&1; then touch "$R6/done/$name"; echo "$(date +%T) done $name"; return 0; fi
    echo "$(date +%T) FAILED $name, tail:"; tail -3 "$log"
  done
  return 1
}
run_bg() { run "$@" & }
