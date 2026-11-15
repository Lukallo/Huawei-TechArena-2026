#!/usr/bin/env bash
# usage: go13_mithil.sh INPUT_DIR LABELS.csv PREFIX   (frozen PREREG run: cuts 1-4, L1 + MDE picks, both picker variants)
set -euo pipefail
IN=$1; LAB=$2; PRE=$3; W=/home/user/ta/r4v2; K=/home/user/ta/r4p/phase2/r3new/r4plan; HERE="$(cd "$(dirname "$0")" && pwd)"
RUN=/tmp/claude-0/-home-user-Huawei-TechArena-2026/d287c916-ab6b-5ae8-aaa1-536e9363e1f6/scratchpad/r3b/run.py
SRC=$W/${PRE}in; mkdir -p $SRC
for f in x_pred.parquet x_pred.csv catalog.csv catalog.parquet round_config.json; do [ -e $IN/$f ] && ln -sf $IN/$f $SRC/$f; done
[ -e $SRC/feedback_long.parquet ] || python -c "
import pandas as pd, glob, os, sys
src = sys.argv[1]; one = os.path.join(src, 'feedback_long.parquet')
parts = sorted(glob.glob(os.path.join(src, 'feedback_long.part*of*.parquet')))
f = pd.read_parquet(one) if os.path.exists(one) else pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
f.to_parquet(sys.argv[2], index=False); print('feedback', len(f))" $IN $SRC/feedback_long.parquet
for d in 1 2 3 4; do
  python $K/make_cut.py $SRC $LAB $d $W/${PRE}c$d
  python $RUN $W/l1 $W/${PRE}c$d $W/${PRE}c$d/L1.csv > $W/${PRE}c$d/l1.log 2>&1
  python $RUN $W/mde $W/${PRE}c$d $W/${PRE}c$d/MDE.csv > $W/${PRE}c$d/mde.log 2>&1
done
cd $HERE
python picker2.py tables $W $PRE 1,2,3,4 $LAB | tail -4
PICKER_BASE=MDE python picker2.py tables $W $PRE 1,2,3,4 $LAB | tail -4
echo "== BLIND base L1 tau 0.2";  python picker2.py blind $W $PRE 1,2,3,4 0.2 | tee blind_${PRE}_L1.out
echo "== BLIND base MDE tau 0.1"; PICKER_BASE=MDE python picker2.py blind $W $PRE 1,2,3,4 0.1 | tee blind_${PRE}_MDE.out
echo "== secondary: L1-base picker vs MDE"; python vsrule.py $W $PRE 1,2,3,4 0.2 MDE | tee vs_mde_${PRE}.out
