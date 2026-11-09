#!/usr/bin/env bash
# box4 J10 (QUEUE): variance reduction inside the kept l15_l14 head. L14 b0 columns from K16 / K24 / K32 fits (b0 recipe
# otherwise), averaged per column by box/box4_l14avg.py (+ each fit's cosf), then JOB-magpie-22's l15_l14 head with
# NSEED=12 MNL_SEEDS=4. Gate vs pool + shipped kept set WITHOUT l15_l14xm (replacement; incumbent ref +0.00021 4/4) and
# vs the full shipped set. Final head only if the arm beats the incumbent as a replacement.
# Worktree ../box4_j10 = claude-dev@76894b4 + loop-magpie@dbc3461 {mg_l1_sals,mg_l11_family,mg_head,mg_l15_driver(unused),
# mg_l9_adapters,mg_l14_sph}.py. Caches: box/work/k24 (box4_fam2.sh). Resumable (skips existing outputs).
#   nohup bash box/drivers/box4_j10.sh > box/logs/box4_j10.log 2>&1 &
set -uo pipefail
BOX=$(cd "$(dirname "$0")/../.." && pwd -P); J=$(cd $BOX/../box4_j10 && pwd -P); cd $J
PY=$J/.venv/bin/python; PK="$PY $BOX/box/drivers/box4_peak.py $PY"
[ -e .venv ] || ln -s $BOX/.venv .venv
mkdir -p data box/logs box/work/l15/l1
for f in train eval meta; do [ -e data/$f.npz ] || ln -s $BOX/data/$f.npz data/$f.npz; done
export POOL=$BOX/adx/pool_rg/pool_r6_rg.npz
C=$BOX/box/work/k24; W=box/work/l15; D=data_j10; N=box4_j10; NT=${NT:-32}; CP=${CP:-16}
L14="MG_ADAPTERS=mg_l9_adapters SPH=8 SPH_MODE=end W0=0 ANC=0.3 WSNC=0.1 INIT=svd WS=0.1 LAM=3 SW=20 A=0.3 BIAS=0 IVAR=1 SKAGG=mean"
export PY PK C W D L14
KB=$BOX/box4_kept

cols() {   # cols K MODE DAY
  K=$1; m=$2; d=$3; o=$D/k$K/l14; mkdir -p $o
  [ -f $o/mg_head_l14_${m}_c$d.npz ] && return 0
  if [ $m = val ]; then c=$C; p=v_; else c=$C; p=final_; fi
  lg=box/logs/cols_k${K}_${m}_d$d.log
  env $L14 K=$K STEP=cols LIN=l14 HMODE=$m DAY=$d CACHE=$c PRE=$p CD=$o OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      MKL_NUM_THREADS=4 $PK -u mg_head.py > $lg 2>&1 &&
    echo "  cols K$K $m d$d done $(date +%T) $(grep -h 'Maximum resident' $lg)" || echo "  cols K$K $m d$d FAILED ($lg)"
}
expo() {   # expo MODE PRE
  [ -f $W/expo_$1.npz ] && return 0
  env MODE=$1 DIR=$C PRE=$2 OUT=$W NAME=expo NOL1=1 EXPO_ONLY=1 N_THREADS=16 $PK -u mg_l11_family.py >> $W/expo_$1.log 2>&1
  [ -f $W/expo_$1.npz ] && echo "  expo $1 done $(date +%T) $(grep -h 'Maximum resident' $W/expo_$1.log | tail -1)"
}
part() {   # part MODE: cols for 3 K, average, expo
  m=$1; nd=$([ $m = val ] && echo 4 || echo 7); flag=$([ $m = val ] && echo VAL_CACHE_DONE || echo FINAL_CACHE_DONE)
  until [ -f $C/$flag ]; do sleep 120; done
  echo "  $m cache ready $(date +%T)"
  expo $m $([ $m = val ] && echo v_ || echo final_) &
  ep=$!
  for K in 16 24 32; do for d in $(seq 1 $nd); do echo "$K $d"; done; done | xargs -P $CP -L 1 bash -c "cols \$0 $m \$1"
  for K in 16 24 32; do for d in $(seq 1 $nd); do [ -f $D/k$K/l14/mg_head_l14_${m}_c$d.npz ] || { echo "$m cols K$K d$d missing: stop"; return 1; }; done; done
  [ -f $D/avg/l14/AVG_${m}_DONE ] || { $PY -u $BOX/box/box4_l14avg.py $m $D/avg/l14 $D/k16/l14 $D/k24/l14 $D/k32/l14 \
      > box/logs/avg_$m.log 2>&1 && touch $D/avg/l14/AVG_${m}_DONE; } || { echo "avg $m failed"; return 1; }
  grep -h -E "corr|AVG_OK" box/logs/avg_$m.log
  wait $ep; [ -f $W/expo_$m.npz ] || { echo "expo $m failed ($W/expo_$m.log)"; return 1; }
  touch $D/PART_${m}_DONE
}
jhead() {   # jhead MODE PRE
  [ -f $W/${N}_$(echo $1 | tr a-z A-Z)_DONE ] && return 0
  env MG_ADAPTERS=mg_l9_adapters LIN=l14 NSEED=12 MNL_SEEDS=4 STEP=head HMODE=$1 CACHE=$C PRE=$2 CD=$D/avg/l14 \
      EXPO=$W/expo_$1.npz OUT=$W NAME=$N NT=$NT OMP_NUM_THREADS=$NT $PK -u mg_head.py > $W/${N}_$1.log 2>&1
}
export -f cols expo part jhead
export N NT CP

echo "=== box4 J10 start $(date '+%F %T')"
part val & vp=$!; part final & fp=$!
wait $vp || { echo "val part failed"; exit 1; }
echo "=== val head start $(date +%T)"
jhead val v_ || { echo "val head FAILED ($W/${N}_val.log)"; exit 1; }
grep -h -E "VAL |POOL |SANITY|Maximum resident" $W/${N}_val.log
for k in xm x; do
  [ -f $W/${N}${k}_va.npy ] || continue
  for base in no_l14xm full; do
    kj=$KB/kept_r7jr$([ $base = full ] || echo _no_l14xm).json
    bash $BOX/box/drivers/box4_gate.sh $kj gate --name ${N}${k}_vs_$base --val $J/$W/${N}${k}_va.npy \
        --val-rows $J/$W/${N}_Rva.npy > $W/${N}${k}_GATED_$base 2>&1
    echo "  ${N}$k vs $base: $(grep -h -E '^GATE|house refit' $W/${N}${k}_GATED_$base | tr '\n' ' ')"
  done
done
# final head if the arm beats the incumbent as a replacement (house vs base-without-l15_l14xm > +0.00021, 4/4) or clears
# the user bar on top of the full set (+0.00010, 4/4). The verdict vs the bar is reported separately in RESULTS.
hz() { $PY -c "import re,sys; m=re.search(r'house refit: cand vs base ([+-]?[0-9.e-]+) .*\((\d)/4', open(sys.argv[1]).read()); print(m.group(1)+' '+m.group(2) if m else 'nan 0')" "$1" 2>/dev/null || echo "nan 0"; }
GO=0
for k in xm x; do
  [ -f $W/${N}${k}_GATED_full ] || continue
  read -r dn pn <<< "$(hz $W/${N}${k}_GATED_no_l14xm)"; read -r df pf <<< "$(hz $W/${N}${k}_GATED_full)"
  echo "  ${N}$k: replacement house $dn ($pn/4) vs incumbent +0.00021; on top of full set $df ($pf/4)"
  $PY -c "import sys; sys.exit(0 if (float('$dn')>2.1e-4 and int('$pn')==4) or (float('$df')>=1e-4 and int('$pf')==4) else 1)" && GO=1
done
wait $fp || { echo "final part failed"; exit 1; }
if [ $GO = 1 ]; then
  echo "=== final head start $(date +%T)"
  jhead final final_ || { echo "final head FAILED ($W/${N}_final.log)"; exit 1; }
  grep -h -E "wrote|Maximum resident" $W/${N}_final.log | tail -3
else
  echo "=== no arm beats the incumbent / clears the bar: final head skipped (final cols kept for a rerun)"
fi
echo "=== box4 J10 end $(date '+%F %T')"; touch $W/${N}_J10_DONE
