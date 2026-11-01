#!/usr/bin/env bash
# loop-magpie RAM gate: tools/loop/r6_ramgate.sh adapted for a machine shared with other loops (playbook section 13).
# Source it from every driver:  . tools/loop/mg_ramgate.sh
#   run    NAME LOG PEAK_GB cmd...   foreground, waits for budget, retries once
#   run_bg NAME LOG PEAK_GB cmd...   same, in the background (use `wait` to join)
# Shared, machine-wide state (every loop on this machine points here): G=/c/loopgate  (launch.lock, reserve/, running/,
# ram.log). Per-loop state: done markers in $LOOP_DIR/done (namespaced, so no loop skips another's job).
# A job starts only when free RAM >= PEAK_GB + HEADROOM, AND this loop's declared live peaks + PEAK_GB <= LOOP_CAP
# (Luka, 1 Nov: "Share, half each" -> magpie uses at most about half of the 31.5 GB machine).
G="/c/loopgate"
LOOP=magpie
LOOP_DIR="/c/Users/luka/magpie/logs_magpie"
HEADROOM=${HEADROOM:-1.5}; RAMP=${RAMP:-120}; LOOP_CAP=${LOOP_CAP:-15}
PY="${PY:-/c/Python314/python.exe}"
mkdir -p "$G/reserve" "$G/running" "$LOOP_DIR/done"
free_gb() { powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d '\r'; }
ramlog_start() {  # one logger per machine, detached so it outlives the driver; writes free GB every 60 s
  if [ -f "$G/ramlog.pid" ] && kill -0 "$(cat "$G/ramlog.pid")" 2>/dev/null; then return; fi
  nohup bash -c 'while :; do echo "$(date "+%m-%d %T") $(powershell -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,2)" | tr -d "\r")" >> "$0/ram.log"; sleep 60; done' "$G" > /dev/null 2>&1 &
  echo $! > "$G/ramlog.pid"
}
BIG=${BIG:-4}; RESERVE_AFTER=${RESERVE_AFTER:-600}
loop_live_gb() {  # sum of declared peaks of this loop's live gated jobs (running/<pid> holds "loop peak")
  local s=0 f p l k
  for f in "$G"/running/*; do [ -f "$f" ] || continue; p=${f##*/}
    kill -0 "$p" 2>/dev/null || { rm -f "$f"; continue; }
    read -r l k < "$f"; [ "$l" = "$LOOP" ] && s=$(awk "BEGIN{print $s + ${k:-0}}"); done
  echo "$s"
}
reserved_gb() {  # largest live reservation held by another process; a reserver yields only to older reservations
  local m=0 f p n mine="$G/reserve/$1" busy=0
  for f in "$G"/running/*; do [ -f "$f" ] || continue; p=${f##*/}
    kill -0 "$p" 2>/dev/null && busy=1 || rm -f "$f"; done
  [ "$busy" = 1 ] || { echo 0; return; }
  for f in "$G"/reserve/*; do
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
    if awk "BEGIN{exit !($1 >= $BIG)}" && [ $(( $(date +%s) - t0 )) -ge "$RESERVE_AFTER" ] && [ ! -f "$G/reserve/$me" ]; then
      echo "$need" > "$G/reserve/$me"; echo "$(date +%T) reserving $need GB"
    fi
    local lt; lt=$(stat -c %Y "$G/launch.lock" 2>/dev/null)   # empty if the lock vanished meanwhile
    [ -n "$lt" ] && [ $(( $(date +%s) - lt )) -gt $(( RAMP + 60 )) ] && rmdir "$G/launch.lock" 2>/dev/null
    if mkdir "$G/launch.lock" 2>/dev/null; then
      local f r u; f=$(free_gb); r=$(reserved_gb "$me"); u=$(loop_live_gb)
      if awk "BEGIN{exit !($f >= $need + $r && $u + $1 <= $LOOP_CAP)}"; then rm -f "$G/reserve/$me"; return 0; fi
      rmdir "$G/launch.lock"; echo "$(date +%T) waiting: need $need GB (+ $r reserved), free $f GB, magpie live $u/$LOOP_CAP GB"
    fi
    sleep 60
  done
}
release_after_ramp() { ( sleep "$RAMP"; rmdir "$G/launch.lock" 2>/dev/null ) & }
run() {
  local name=$1 log=$2 peak=$3; shift 3
  [ -f "$LOOP_DIR/done/$name" ] && { echo "$(date +%T) skip $name (done)"; return 0; }
  ramlog_start
  for attempt in 1 2; do
    wait_budget "$peak"; echo "$(date +%T) start $name (attempt $attempt, peak ${peak} GB, free $(free_gb) GB)"
    release_after_ramp
    echo "$LOOP $peak" > "$G/running/$BASHPID"
    if env "$@" > "$log" 2>&1; then rm -f "$G/running/$BASHPID"; touch "$LOOP_DIR/done/$name"; echo "$(date +%T) done $name"; return 0; fi
    rm -f "$G/running/$BASHPID"
    echo "$(date +%T) FAILED $name, tail:"; tail -3 "$log"
  done
  return 1
}
run_bg() { run "$@" & }
