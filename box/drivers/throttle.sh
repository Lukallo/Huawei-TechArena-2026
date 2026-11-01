#!/usr/bin/env bash
# Keep the box near its core count: jobs listed in box/work/paused.txt (one group per line: a DATA_DIR such as
# box/work/k18r5, or "dnet:TAG") were SIGSTOPped; every 120 s, if the 1-min load < LOW (80), SIGCONT the first group.
#   nohup bash box/drivers/throttle.sh > box/logs/throttle.log 2>&1 &     stops itself when paused.txt is empty
cd "$(dirname "$0")/../.."; LOW=${LOW:-80}; F=box/work/paused.txt
pids_of() {  # $1 = group
  case $1 in
    dnet:*) pgrep -f "^python box/dnet.py" | while read p; do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "TAG=${1#dnet:}" && echo $p; done ;;
    *) pgrep -f '^python ' | while read p; do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "DATA_DIR=$1" && echo $p; done ;;
  esac
}
[ "$1" = stop ] && { shift; for g in "$@"; do p=$(pids_of $g); [ -n "$p" ] && kill -STOP $p; echo $g >> $F; echo "paused $g: $p"; done; exit; }
while [ -s $F ]; do
  sleep 120
  l=$(awk '{print int($1)}' /proc/loadavg)
  if [ $l -lt $LOW ]; then
    g=$(head -n 1 $F); p=$(pids_of $g); [ -n "$p" ] && kill -CONT $p; sed -i 1d $F
    echo "$(date +%T) load $l: resumed $g ($p)"
  fi
done
echo "$(date +%T) nothing paused, exiting"
