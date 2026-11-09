#!/usr/bin/env bash
# BOX_JOBS JOB-magpie-1 (worktree jobs/m1 @6bfa7a7) + JOB-magpie-2 (jobs/m2 @089c3b0), at most P runs at once.
#   nohup bash box/drivers/job_magpie.sh > box/logs/job_magpie.log 2>&1 &     done marker: jobs/MAGPIE_DONE
# Each run writes jobs/<wt>/<log>; a line's own done marker is jobs/<wt>/<log>.done.
cd "$(dirname "$0")/../.."; R=$PWD; J=$(dirname $R)/jobs; P=${P:-4}
export POOL=$R/adx/pool_rg/pool_r6_rg.npz
cat > $J/magpie_cmds.txt <<EOF
m1 mg_l1b.log MODE=head INIT=svd K=16 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3 NR=600 NSEED=2 NT=12 OUTN=mg_l1b
m1 mg_l1k32.log MODE=head INIT=svd K=32 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3 NR=600 NSEED=2 NT=12 OUTN=mg_l1k32
m2 fin_l1b.log MODE=final INIT=svd K=16 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=12 OUTN=mg_l1b
m2 fin_l1k32.log MODE=final INIT=svd K=32 WS=0.1 LAM=3 SW=20 TRDAYS=1,2,3,4,5,6 NR=660 NSEED=2 NT=12 OUTN=mg_l1k32
EOF
for cfg in "16 0.25 3 rand" "16 0.1 10 svd" "24 0.1 3 svd" "32 0.25 3 svd" "48 0.1 3 svd" "48 0.1 10 svd" "64 0.1 10 svd" "16 0.05 3 svd"; do
  set -- $cfg
  echo "m2 grid_k$1w$2l$3$4.log MODE=head INIT=$4 K=$1 WS=$2 LAM=$3 SW=20 TRDAYS=1,2,3 NR=600 NSEED=2 NT=8 OUTN=mg_l1_k$1w$2l$3$4" >> $J/magpie_cmds.txt
done
run1() {
  wt=$1; lg=$2; shift 2; d=$J/$wt
  [ -f $d/$lg.done ] && return
  echo "start $wt $lg $(date +%T)"
  (cd $d && /usr/bin/time -v env OMP_NUM_THREADS=8 "$@" .venv/bin/python -u mg_l1_sals.py > $lg 2>&1) && touch $d/$lg.done
  echo "end $wt $lg $(date +%T) rc=$? $(grep -h 'Maximum resident' $d/$lg)"
}
export -f run1; export J
xargs -P $P -L 1 bash -c 'run1 "$@"' _ < $J/magpie_cmds.txt
touch $J/MAGPIE_DONE; echo "ALL DONE $(date '+%F %T')"
