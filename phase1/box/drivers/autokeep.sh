#!/usr/bin/env bash
# Unattended keeper: every 2 min, for each box family whose gate PASSed and whose final exists, re-gate it against
# pool + current kept (siblings overlap), keep it if it still passes (w = fixed-weight best, else 2), and once the kept
# gain over the pool (0.81747) is >= +0.00015 (and grows by >= +0.00005 after the last CSV), write and upload a
# candidate CSV (box_auto_<n>.csv -> release box-candidates). Logs to box/RESULTS.md and commits to claude-dev.
#   nohup bash box/drivers/autokeep.sh > box/logs/autokeep.log 2>&1 &      stop: touch box/work/AUTOKEEP_STOP
cd "$(dirname "$0")/../.."; PY=.venv/bin/python; LAST=box/work/autokeep_last_csv_val; [ -f $LAST ] || echo 0.81747 > $LAST
commit() { git add box/RESULTS.md box/kept.json box/gate_log.tsv >/dev/null 2>&1
           git commit -q -m "box autokeep: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && git pull -q --rebase --autostash origin claude-dev && git push -q origin claude-dev; }
while [ ! -f box/work/AUTOKEEP_STOP ]; do
  for g in box/work/k*/fam_*_GATED; do
    [ -e "$g" ] || continue; grep -q '^GATE .*PASS' $g || continue
    D=$(dirname $g); N=$(basename $g _GATED); N=${N#fam_}
    [ -f $D/fam_${N}_FINAL_DONE ] || continue
    [ -f $D/fam_${N}_AUTOKEPT ] || [ -f $D/fam_${N}_AUTODROP ] && continue
    out=$($PY box/gate.py gate --name ${N}_re --val $D/fam_${N}_pva_bag.npy --val-rows $D/fam_${N}_Rva.npy 2>&1)
    v=$(echo "$out" | grep '^GATE')
    if echo "$v" | grep -q PASS; then
      w=$(echo "$v" | grep -oE 'w=[0-9.]+' | head -1 | cut -d= -f2); w=${w:-2}
      k=$($PY box/gate.py keep --name $N --val $D/fam_${N}_pva_bag.npy --val-rows $D/fam_${N}_Rva.npy \
            --ev $D/l1/fam_${N}_ev.npy --ev-rows $D/final_Rev.npy --w $w 2>&1 | tail -1)
      touch $D/fam_${N}_AUTOKEPT; echo "$(date +%T) KEPT $N w=$w: $v | $k"
      printf -- "- autokeep %s: KEPT %s w=%s. Re-gate vs pool+kept: %s. %s\n" "$(date '+%m-%d %H:%M')" $N $w "$v" "$k" >> box/RESULTS.md
      $PY box/export_pool.py box_pool.npz >/dev/null 2>&1 && $PY box/ghrel.py upload box-results box_pool.npz >/dev/null && $PY box/ghrel.py upload box-results box_pool.json >/dev/null && echo "$(date +%T) exported box_pool.npz (J7)"
      commit "keep $N"
    else
      touch $D/fam_${N}_AUTODROP; echo "$(date +%T) DROP $N on re-gate: $v"
      printf -- "- autokeep %s: %s passed alone but fails vs pool+kept: %s\n" "$(date '+%m-%d %H:%M')" $N "$v" >> box/RESULTS.md
    fi
  done
  val=$($PY box/gate.py show 2>/dev/null | grep -oE 'val 0\.[0-9]+' | head -1 | cut -d' ' -f2)
  if [ -n "$val" ] && $PY -c "import sys; v,l=float('$val'),float(open('$LAST').read()); sys.exit(0 if v-0.81747>=0.00015 and v-l>=0.00005 else 1)"; then
    n=$(ls box_auto_*.csv 2>/dev/null | wc -l); f=box_auto_$((n+1)).csv
    $PY box/gate.py write --out $f && $PY box/ghrel.py upload box-candidates $f && echo $val > $LAST
    s=$($PY box/gate.py show 2>&1 | tail -1)
    echo "$(date +%T) CANDIDATE $f: $s"
    sed -i "0,/^Newest candidate CSV lines/s//CANDIDATE $f (autokeep $(date '+%m-%d %H:%M')): $s\n\nNewest candidate CSV lines/" box/RESULTS.md
    commit "candidate $f"
  fi
  sleep 120
done
