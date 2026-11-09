#!/usr/bin/env bash
# box6 J15: YASASHWI70/techarena_ctr@40a4cab stack8, run unchanged except cutoff (CTR_CUTOFF) and threads.
#   bash box/drivers/box6_j15.sh v4     # our VAL_DAY=4 split: cutoff Jan 24, stacker pseudo-cutoffs Jan 21-23 (theirs 22-26 shifted -3, 19/20 dropped: no train events before them)
#   bash box/drivers/box6_j15.sh final  # real train/eval, their default cutoffs Jan 22-26
set -uo pipefail
RUN=$1; ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel); cd "$ROOT"
PY=$ROOT/box/ext/venv_yas/bin/python; PEAK=$ROOT/box/drivers/box6_peak.py
if [ "$RUN" = v4 ]; then D=box/ext/yasashwi_v4; export CTR_CUTOFF=1737676800; DAYS="21 22 23"
else D=box/ext/yasashwi; export CTR_CUTOFF=1737936000; DAYS="22 23 24 25 26"; fi
export CTR_DEVICE=cpu CTR_THREADS=${THREADS:-48} OMP_NUM_THREADS=${THREADS:-48} MKL_NUM_THREADS=${THREADS:-48}
MARK=box/logs/box6_j15_$RUN; rm -f $MARK.done $MARK.failed
cd $D
$PY $PEAK $PY main.py prepare || { touch $ROOT/$MARK.failed; exit 1; }
$PY $PEAK $PY main.py submit --days $DAYS --variants i12u i12u2 i12a i12b i12c i13u i11u i12l i12s2 t7a t3c d12drop d12a n40 \
    iaf iaf2 iafu i12t i12tf i12t1 --rounds pipeline/stack8_rounds.json --out submissions/box6_yas_$RUN.csv \
  || { touch $ROOT/$MARK.failed; exit 1; }
touch $ROOT/$MARK.done
