#!/usr/bin/env bash
# Gate each JOB-magpie-2 grid output as it finishes (vs pool + kept). Results: ../jobs/m2/<log>.gated
cd "$(dirname "$0")/../.."; J=../jobs/m2
while true; do
  for d in $J/grid_*.log.done; do
    [ -e "$d" ] || continue; lg=${d%.done}; [ -f $lg.gated ] && continue
    n=$(grep -o 'OUTN=[^ ]*' $J/../magpie_cmds.txt | cut -d= -f2 | grep "$(basename $lg .log | sed 's/^grid_//')" | head -1)
    [ -f $J/data/${n}_va.npy ] || continue
    .venv/bin/python box/gate.py gate --name $n --val $J/data/${n}_va.npy --val-rows $J/data/mg_l1_Rva.npy > $lg.gated 2>&1
    echo "$(date +%T) $n: $(grep -E '^GATE|alone' $lg.gated | tr '\n' ' ')"
  done
  [ -f ../jobs/MAGPIE_DONE ] && [ $(ls $J/grid_*.log.done 2>/dev/null | wc -l) -eq $(ls $J/grid_*.log.gated 2>/dev/null | wc -l) ] && break
  sleep 60
done
echo "magpie grid gated $(date +%T)"
