#!/bin/sh
# usage: sh go13.sh LABELS.csv [INPUT_DIR] [SOLUTION.py]   (run from r4plan/) ; writes out13/
LAB=$1; IN=${2:-C:/Users/luka/Documents/Huawei/phase-2-round-3-input}; SOL=${3:-../r4fast/solution.py}
P=/c/Users/luka/Documents/Huawei/Huawei-TechArena-2026/.venv/Scripts/python.exe; O=out13; mkdir -p $O
$P run_cands.py $SOL $IN $O/r3p L1 MD MDE MDEW MDW5 > $O/r3p.log 2>&1
$P ../r4kit/r3labels.py $IN $LAB $O/r3p/L1.csv $O/r3p/MD.csv $O/r3p/MDE.csv $O/r3p/MDEW.csv 2>&1 | grep -v -i warn | grep -v "ret = " > $O/kit.txt &
$P r4extra.py $IN $LAB 2>&1 | grep -v Warn > $O/extra.txt &
for d in 1 2 3; do ( $P make_cut.py $IN $LAB $d $O/c$d > $O/c$d.log 2>&1 && $P run_cands.py $SOL $O/c$d $O/c$d/p L1 L1B MC MD MDE MDS >> $O/c$d.log 2>&1 && \
  $P ../r4kit/r3labels.py $O/c$d $LAB $O/c$d/p/L1.csv $O/c$d/p/L1B.csv $O/c$d/p/MC.csv $O/c$d/p/MD.csv $O/c$d/p/MDE.csv $O/c$d/p/MDS.csv 2>&1 | grep -v -i warn | grep -v "ret = " > $O/cut$d.txt; rm -f $O/c$d/feedback_long.parquet ) & done
wait
$P decide.py $O | tee $O/decision.txt
grep -E "^lock-in|^   in-round-clicked|^slate size|^cold rows" $O/kit.txt; cat $O/extra.txt
