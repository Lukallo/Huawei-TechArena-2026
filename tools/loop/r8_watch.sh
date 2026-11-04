#!/usr/bin/env bash
# R8 unattended watcher: every 10 min, pull any new va_<fam>.npy for our jobs (f3pm*, r8*, adarsh*) from the box-results
# releases, gate it over the base with r8_gate.py (family mode), and log it to CANDIDATES.txt. Runs even when the
# Claude session is paused.
cd "/c/Users/Adarsh Arun/Downloads/Huawei-TechArena-2026" || exit 1
PY="$HOME/.venvs/techarena/Scripts/python.exe"; IN=data/r8/in; mkdir -p $IN logs_r6/r8_done
while true; do
  BASE=data/r8/box2_PROBE_P5_va.npy; [ -f data/r8/b176_va.npy ] && BASE=data/r8/b176_va.npy
  for R in $(gh release list -R Lukallo/Huawei-TechArena-2026 -L 20 2>/dev/null | awk -F'\t' '{print $3}' | grep -i box); do
    gh release download "$R" -R Lukallo/Huawei-TechArena-2026 -D $IN --skip-existing -p "va_f3pm*" -p "va_r8*" -p "va_adarsh*" -p "f3pm*va*.npy" 2>/dev/null
  done
  for f in $IN/*.npy; do
    [ -f "$f" ] || continue; n=$(basename "$f" .npy)
    [ -f logs_r6/r8_done/$n ] && continue
    "$PY" r8_gate.py "$n" "$f" family "$BASE" >> logs_r6/r8_watch.log 2>&1 && touch logs_r6/r8_done/$n
  done
  echo "$(date +%H:%M) tick" >> logs_r6/r8_watch.log
  sleep 600
done
