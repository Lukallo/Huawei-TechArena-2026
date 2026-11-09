#!/usr/bin/env bash
# pipeline.py writes its caches first and then trains its own LightGBM bag (val: early-stopped model + 4-model bag; final:
# 4-model bag), which the box never uses (box/family.py trains the family). This loop kills a pipeline once its cache is
# complete and writes the lineage markers fam2.sh would write. Runs until box/work/REAPER_STOP exists.
#   nohup bash box/drivers/reaper.sh > box/logs/reaper.log 2>&1 &
cd "$(dirname "$0")/../.."
old() { [ -f "$1" ] && [ $(( $(date +%s) - $(stat -c %Y "$1") )) -gt 60 ]; }     # written and untouched for 60 s
pyof() { for p in $(pgrep -f "^python pipeline.py $1"); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "DATA_DIR=$2" && echo $p; done; true; }
while [ ! -f box/work/REAPER_STOP ]; do
  for W in box/work/k*; do
    [ -d $W ] || continue; L=$(basename $W)
    # val: cache = v_{Xtr,ytr,Rtr,Xva,yva,Rva,cols}; saved together before any training
    if [ ! -f $W/VAL_CACHE_DONE ] && old $W/v_Rva.npy && old $W/v_cols.txt; then
      p=$(pyof val $W); [ -n "$p" ] && kill $p && echo "$(date +%T) $L: val cache complete, killed bag training ($p)"
      touch $W/VAL_CACHE_DONE
    fi
    # final: cache = F/final_{Xtr,ytr,Rtr,cols,Xev,Rev}; final_Rev is the last file saved before the bag
    if [ ! -f $W/FINAL_CACHE_DONE ] && old $W/F/final_Rev.npy && old $W/F/final_cols.txt; then
      p=$(pyof final $W/F); [ -n "$p" ] && kill $p && echo "$(date +%T) $L: final cache complete, killed bag training ($p)"
      for f in $W/F/final_*; do ln -sf F/$(basename $f) $W/$(basename $f); done
      K=$(grep -oE 'K_SVD=[0-9]+' $W/val.log 2>/dev/null | head -1)
      [ -f $W/final_meta.txt ] || echo "${K:-K_SVD=?}" > $W/final_meta.txt
      touch $W/FINAL_CACHE_DONE
    fi
  done
  sleep 60
done
