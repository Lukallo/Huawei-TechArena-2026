#!/usr/bin/env bash
# box1: touch VAL/FINAL_CACHE_DONE for twin caches whose wrapper subshell was killed (pipeline still running). Polls every 10 s.
cd "$(dirname "$0")/../.."
running() { for p in $(pgrep -f "^python pipeline.py"); do tr "\0" "\n" < /proc/$p/environ 2>/dev/null | grep -qx "DATA_DIR=$1" && return 0; done; return 1; }
todo="box/work/i2c_r18tw/F:final box/work/i2c_r25gb1:val box/work/i2c_r25gb1/F:final"
while [ -n "$todo" ]; do left=""
  for t in $todo; do d=${t%:*}; m=${t#*:}
    if running $d; then left="$left $t"; continue; fi
    if [ $m = val ]; then [ -f $d/v_Xva.npy ] && touch $d/VAL_CACHE_DONE && echo "$(date -u +%T) $d val DONE"
    else w=${d%/F}; [ -f $d/final_Xev.npy ] && touch $w/FINAL_CACHE_DONE && echo "$(date -u +%T) $d final DONE"; fi
  done; todo=$left; sleep 10; done
