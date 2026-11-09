#!/usr/bin/env bash
# Memory ceiling for the box: every 30 s, if used memory (total - available) > HI GB, SIGSTOP the youngest running
# python job of this user (> 1 GB RSS); when used < LO GB, SIGCONT the oldest stopped one. Log: box/logs/memguard.log
cd "$(dirname "$0")/../.."; HI=${HI:-150}; LO=${LO:-120}; S=box/work/memguard_stopped.txt; touch $S
used() { awk '/MemTotal/{t=$2}/MemAvailable/{a=$2}END{print int((t-a)/1048576)}' /proc/meminfo; }
while true; do
  u=$(used)
  if [ $u -gt $HI ]; then
    p=$(ps -u $(id -u) -o pid=,etimes=,rss=,stat=,comm= | awk '$5 ~ /python/ && $3 > 1048576 && $4 !~ /T/' | sort -k2 -n | head -1 | awk '{print $1}')
    [ -n "$p" ] && kill -STOP $p && echo $p >> $S && echo "$(date +%T) used ${u}G > ${HI}G: paused $p $(ps -o args= -p $p | cut -c1-80)"
  elif [ $u -lt $LO ] && [ -s $S ]; then
    p=$(head -1 $S); sed -i 1d $S; kill -CONT $p 2>/dev/null && echo "$(date +%T) used ${u}G < ${LO}G: resumed $p"
  fi
  sleep 30
done
