#!/usr/bin/env bash
# box4 R66 R38 fidelity check (Marsellus 14:30): does R38 MML still beat its init on a twin? PASS (v4 behaves like real) =
# MML from avgsals no longer beats avgsals by > +0.005 cos-to-truth in the rare bins. Arg 1 = twin dir RELATIVE to ../box4_r23
# holding twin.npz + truth.npz (osprey's v4 output). Steps, each skipped if its output exists: (a) pipeline format (magpie's
# mg_c4_twin3_fmt.py, OUT -> the twin dir), (b) K14 FT on the twin, (c) lsphfit -> sphfit_c<C4>_k14_lw.npy, (d) sALS averaging
# (mg_c5_avgsals.py) -> sphfit_c<C4>_k14_avgsals.npy, (e) R38 MML (box/box4_r38_mml.py, S 128, KS 2, 6 epochs) from sphfit and
# from avgsals; per-epoch cos-to-truth by click bins 1-10 / 11-30 / 31+ (magpie's LS gauge). Same recipe as the v3 run (R38).
#   nohup bash box/drivers/box4_r66_r38.sh work_c4/twin4 > box/logs/box4_r66_r38.log 2>&1 &
set -euo pipefail
TW=$1; B=$(cd "$(dirname "$0")/../.." && pwd -P); W=$(cd $B/../box4_r23 && pwd -P); cd $W; . .venv/bin/activate
PK="python $B/box/drivers/box4_peak.py"; L=$B/box/logs; C4=1737676800; export PYTHONPATH=.; N=$(basename $TW)
say() { echo "$(date -u '+%F %T') UTC $*"; }
[ -f $TW/twin.npz ] && [ -f $TW/truth.npz ] || { echo "missing $TW/twin.npz or truth.npz"; exit 1; }
say "R66 R38 check on $W/$TW"
if [ ! -f $TW/train.npz ]; then
  sed "s#^OUT = 'work_c4/twin3'#OUT = '$TW'#" tools/loop/mg_c4_twin3_fmt.py > tools/loop/box4_fmt_$N.py
  grep -q "^OUT = '$TW'" tools/loop/box4_fmt_$N.py && ! grep -v "^\s*#" tools/loop/box4_fmt_$N.py | grep -q "work_c4/twin3" || { echo "fmt patch: twin3 data path still present"; grep -n "work_c4/twin3" tools/loop/box4_fmt_$N.py; exit 1; }
  say "(a) format"; $PK python -u tools/loop/box4_fmt_$N.py > $L/box4_r66_${N}_fmt.log 2>&1
fi
[ -f $TW/ft_c${C4}_k14_r0.4_c0.35_e8.npz ] || { say "(b) K14 FT"; DATA_DIR=$TW K_SVD=14 N_THREADS=24 $PK python -u build_ft.py 4 > $L/box4_r66_${N}_ft.log 2>&1; }
[ -f $TW/sphfit_c${C4}_k14_lw.npy ] || { say "(c) lsphfit"; DATA_DIR=$TW VAL_DAY=4 K_SVD=14 N_THREADS=24 $PK python -u lsphfit.py > $L/box4_r66_${N}_lsphfit.log 2>&1; }
[ -f $TW/sphfit_c${C4}_k14_avgsals.npy ] || { say "(d) avgsals"; DATA_DIR=$TW K=14 IN_TAG=_lw OUT_TAG=_avgsals DAYS=4 OMP_NUM_THREADS=24 \
  $PK python -u $B/tools/loop/mg_c5_avgsals.py > $L/box4_r66_${N}_avgsals.log 2>&1; }
mkdir -p work_c5
say "(e) MML from sphfit and from avgsals"
for I in lw avgsals; do
  TWIN=$TW VINIT=$TW/sphfit_c${C4}_k14_$I.npy OUT=work_c5/r66_${N}_mml_$I.npy S=128 EPOCHS=6 KS=2.0 NT=24 \
    $PK python -u $B/box/box4_r38_mml.py > $L/box4_r66_${N}_mml_$I.log 2>&1 &
done; wait
for I in lw avgsals; do echo "== MML from $I"; grep -E "est beta|init|epoch|FINAL" $L/box4_r66_${N}_mml_$I.log | sed -E 's/marginal loglik ([-0-9.]+).*item cos-to-truth/ll \1 cos/' | cut -c1-130; done
say "R66 R38 check done"
