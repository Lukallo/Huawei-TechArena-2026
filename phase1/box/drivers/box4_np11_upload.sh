#!/bin/bash
# box4: wait for NP11 seeds 4-7 (80ecdf6 worktree) to finish, then upload every leg file to box-results-3 and verify by re-download md5.
W=/home/dcvetkovic/work/perftest/np11_80ecdf6; R=/home/dcvetkovic/work/perftest/Huawei-TechArena-2026; PY=$R/.venv/bin/python
until grep -q NP11_DONE $W/box/logs/fableB_np11_driver_s4567.log 2>/dev/null; do sleep 30; done
cd $W/box/work/fableB; ls fableB_np11_*_s[4567].npy fableB_np11_*_rows.npy 2>/dev/null
for f in fableB_np11_{va,d6,ev}_s{4,5,6,7}.npy; do [ -s $f ] || { echo "MISSING $f"; continue; }; $PY $R/box/ghrel.py upload box-results-3 $f >/dev/null || echo "upfail $f"; done
S=$(mktemp -d); cd $S; for f in fableB_np11_{va,d6,ev}_s{4,5,6,7}.npy; do $PY $R/box/ghrel.py download box-results-3 $f >/dev/null 2>&1; done
cd $W/box/work/fableB; for f in fableB_np11_{va,d6,ev}_s{4,5,6,7}.npy; do a=$(md5sum $f | cut -c1-8); b=$(md5sum $S/$f 2>/dev/null | cut -c1-8); echo "$f $a $([ "$a" = "$b" ] && echo verified || echo MISMATCH:$b)"; done
grep -h "AUC" $W/box/logs/fableB_np11_*_s[4567].log | tail -12
echo NP11_UPLOAD_DONE $(date -u +%H:%M)
