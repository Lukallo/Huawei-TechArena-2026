#!/usr/bin/env bash
# loop-feinmaster RAM gate: tools/loop/r6_ramgate.sh / mg_ramgate.sh ported to Linux (cloud container 15 GB no swap; also local Linux/WSL).
# Source it from every driver:  . tools/loop/fm_ramgate.sh
#   run    NAME LOG PEAK_GB cmd...   foreground, waits for budget, retries once, writes done/NAME
#   run_bg NAME LOG PEAK_GB cmd...   same, in the background (use `wait` to join)
# This container runs only feinmaster, but the gate state dir is machine-wide anyway (playbook section 13).
# A job starts when MemAvailable >= PEAK + HEADROOM (+ older reservations) and this loop's live declared peaks + PEAK <= LOOP_CAP.
# No swap here: an overshoot is an OOM kill, so declare honest peaks (measure with /usr/bin/time -v on first run).
LOOP=feinmaster
FM_ROOT="${FM_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOOP_DIR="$FM_ROOT/logs_feinmaster"
G="${LOOPGATE:-$(dirname "$FM_ROOT")/loopgate}"   # next to the repo folder, as on the cloud box
# LOOP_CAP default scales with the machine: total RAM minus 8 GB (OS, browser, Claude Code and its subagents),
# or 13 GB on machines under 20 GB (the 15 GB cloud container). 32 GB -> about 23 GB. Override with LOOP_CAP=<GB>.
_mem_total_gb=$(awk '/^MemTotal:/{printf "%.1f", $2/1048576}' /proc/meminfo)
_cap_default=$(awk "BEGIN{t=$_mem_total_gb; c=(t < 20) ? 13 : t - 8; printf \"%d\", c}")
HEADROOM=${HEADROOM:-1.5}; RAMP=${RAMP:-120}; LOOP_CAP=${LOOP_CAP:-$_cap_default}
PY="${PY:-python3}"
mkdir -p "$G/reserve" "$G/running" "$LOOP_DIR/done"
free_gb() { awk '/^MemAvailable:/{printf "%.2f", $2/1048576}' /proc/meminfo; }
ramlog_start() {  # one logger per machine, detached; free GB every 60 s
  if [ -f "$G/ramlog.pid" ] && kill -0 "$(cat "$G/ramlog.pid")" 2>/dev/null; then return; fi
  nohup bash -c 'while :; do echo "$(date "+%m-%d %T") $(awk "/^MemAvailable:/{printf \"%.2f\", \$2/1048576}" /proc/meminfo) $(df -BG --output=avail "$FM_ROOT" | tail -1)" >> "$0/ram.log"; sleep 60; done' "$G" > /dev/null 2>&1 &
  echo $! > "$G/ramlog.pid"
}
BIG=${BIG:-4}; RESERVE_AFTER=${RESERVE_AFTER:-600}
loop_live_gb() {
  local s=0 f p l k
  for f in "$G"/running/*; do [ -f "$f" ] || continue; p=${f##*/}
    kill -0 "$p" 2>/dev/null || { rm -f "$f"; continue; }
    read -r l k < "$f"; [ "$l" = "$LOOP" ] && s=$(awk "BEGIN{print $s + ${k:-0}}"); done
  echo "$s"
}
reserved_gb() {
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
wait_budget() {
  local need t0 me=$BASHPID; need=$(awk "BEGIN{print $1 + $HEADROOM}"); t0=$(date +%s)
  while :; do
    if awk "BEGIN{exit !($1 >= $BIG)}" && [ $(( $(date +%s) - t0 )) -ge "$RESERVE_AFTER" ] && [ ! -f "$G/reserve/$me" ]; then
      echo "$need" > "$G/reserve/$me"; echo "$(date +%T) reserving $need GB"
    fi
    local lt; lt=$(stat -c %Y "$G/launch.lock" 2>/dev/null)
    [ -n "$lt" ] && [ $(( $(date +%s) - lt )) -gt $(( RAMP + 60 )) ] && rmdir "$G/launch.lock" 2>/dev/null
    if mkdir "$G/launch.lock" 2>/dev/null; then
      local f r u; f=$(free_gb); r=$(reserved_gb "$me"); u=$(loop_live_gb)
      if awk "BEGIN{exit !($f >= $need + $r && $u + $1 <= $LOOP_CAP)}"; then rm -f "$G/reserve/$me"; return 0; fi
      rmdir "$G/launch.lock"; echo "$(date +%T) waiting: need $need GB (+ $r reserved), free $f GB, feinmaster live $u/$LOOP_CAP GB"
    fi
    sleep 60
  done
}
release_after_ramp() { ( sleep "$RAMP"; rmdir "$G/launch.lock" 2>/dev/null ) & }
run() {
  local name=$1 log=$2 peak=$3; shift 3
  [ -f "$LOOP_DIR/done/$name" ] && { echo "$(date +%T) skip $name (done)"; return 0; }
  local dg; dg=$(df -BG --output=avail "$FM_ROOT" | tail -1 | tr -dc 0-9)
  [ "${dg:-0}" -lt "${DISK_MIN:-4}" ] && { echo "$(date +%T) FAILED $name: disk ${dg} GB < ${DISK_MIN:-4} GB"; return 1; }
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
