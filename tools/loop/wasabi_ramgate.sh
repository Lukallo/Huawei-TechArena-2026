#!/usr/bin/env bash
# loop-wasabi copy of the Round 6 shared RAM gate. Source it from every driver:  . r6_ramgate.sh  (state and logs in logs_r6/)
#   run    NAME LOG PEAK_GB cmd...   foreground, waits for budget, retries once
#   run_bg NAME LOG PEAK_GB cmd...   same, in the background (use `wait` to join)
# A job starts only when free RAM >= PEAK_GB + HEADROOM (1.5 GB). Launches from all agents are serialised by a mkdir
# lock, and each launch holds the lock for RAMP seconds so the next check sees the new job's memory.
# A job whose .done marker exists is skipped (never rerun finished work).
R6="/c/loopgate"   # machine-wide gate folder (playbook 13); loop-wasabi namespaces job names as wasabi_*
HEADROOM=${HEADROOM:-1.5}; RAMP=${RAMP:-120}
PY="${PY:-python}"
mkdir -p "$R6/done"
free_gb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d '\r'; }
ramlog_start() {  # one logger per machine, detached so it outlives the driver; writes free GB every 60 s
  if [ -f "$R6/ramlog.pid" ] && kill -0 "$(cat "$R6/ramlog.pid")" 2>/dev/null; then return; fi
  nohup bash -c 'while :; do echo "$(date "+%m-%d %T") $(powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d "\r")" >> "$0/ram.log"; sleep 60; done' "$R6" > /dev/null 2>&1 &
  echo $! > "$R6/ramlog.pid"
}
# Anti-starvation: a job with PEAK >= BIG that has waited RESERVE_AFTER seconds writes logs_r6/reserve/<pid> with its
# need. While a live reservation from another job exists, a job may start only if free >= its need + the reserved need.
BIG=${BIG:-4}; RESERVE_AFTER=${RESERVE_AFTER:-600}
mkdir -p "$R6/reserve" "$R6/running"
reserved_gb() {  # largest live reservation held by another process; a reserver yields only to older reservations
  local m=0 f p n mine="$R6/reserve/$1" busy=0
  # reservations only mean something while a gated job is running (its RAM will come back); otherwise ignore them
  for f in "$R6"/running/*; do [ -f "$f" ] || continue; p=${f##*/}
    kill -0 "$p" 2>/dev/null && busy=1 || rm -f "$f"; done
  [ "$busy" = 1 ] || { echo 0; return; }
  for f in "$R6"/reserve/*; do
    [ -f "$f" ] || continue; p=${f##*/}
    [ "$p" = "$1" ] && continue
    kill -0 "$p" 2>/dev/null || { rm -f "$f"; continue; }
    [ -f "$mine" ] && ! [ "$f" -ot "$mine" ] && continue
    n=$(cat "$f"); m=$(awk "BEGIN{print ($n > $m) ? $n : $m}")
  done
  echo "$m"
}
wait_budget() {  # $1 = peak GB of the job about to start
  local need t0 me=$BASHPID; need=$(awk "BEGIN{print $1 + $HEADROOM}"); t0=$(date +%s)
  while :; do
    if awk "BEGIN{exit !($1 >= $BIG)}" && [ $(( $(date +%s) - t0 )) -ge "$RESERVE_AFTER" ] && [ ! -f "$R6/reserve/$me" ]; then
      echo "$need" > "$R6/reserve/$me"; echo "$(date +%T) reserving $need GB"
    fi
    # a lock older than RAMP + 60 s belongs to a dead launcher: clear it
    local lt; lt=$(stat -c %Y "$R6/launch.lock" 2>/dev/null)   # empty if the lock vanished meanwhile
    [ -n "$lt" ] && [ $(( $(date +%s) - lt )) -gt $(( RAMP + 60 )) ] && rmdir "$R6/launch.lock" 2>/dev/null
    if mkdir "$R6/launch.lock" 2>/dev/null; then
      local f r; f=$(free_gb); r=$(reserved_gb "$me")
      awk "BEGIN{exit !($f >= $need + $r)}" && { rm -f "$R6/reserve/$me"; return 0; }
      rmdir "$R6/launch.lock"; echo "$(date +%T) waiting: need $need GB (+ $r reserved), free $f GB"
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
    touch "$R6/running/$BASHPID"
    if env "$@" > "$log" 2>&1; then rm -f "$R6/running/$BASHPID"; touch "$R6/done/$name"; echo "$(date +%T) done $name"; return 0; fi
    rm -f "$R6/running/$BASHPID"
    echo "$(date +%T) FAILED $name, tail:"; tail -3 "$log"
  done
  return 1
}
run_bg() { run "$@" & }
