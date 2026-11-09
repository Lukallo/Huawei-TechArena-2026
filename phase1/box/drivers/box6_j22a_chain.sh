#!/usr/bin/env bash
# box6 J22a chain: K20 caches (box6_fam2.sh k20 20) -> K20 expo caches -> loop-magpie@d874297 worktree ../box6_jobs/j18k20
# (local edits: GNU time -> box6_peak.py in mg_l15_driver.sh; SEED0 offset in mg_head.py) -> mg_l15_driver run on K20 -> box6_j22.sh
set -uo pipefail
cd "$(dirname "$0")/../.."; B=$(pwd -P); D=box/work/k20; WT=$B/../box6_jobs/j18k20
say() { echo "[$(date -u +%H:%M:%S)] $*"; }
until [ -f $D/FAM_DONE ]; do pgrep -f "box6_fam2.sh k20" >/dev/null || [ -f $D/FAM_DONE ] || { say "k20 caches died"; exit 1; }; sleep 60; done
say "k20 caches done"
. .venv/bin/activate; export OMP_NUM_THREADS=24 OPENBLAS_NUM_THREADS=24 MKL_NUM_THREADS=24
for m in val final; do [ -f $D/expo_$m.npz ] || python box/drivers/box6_peak.py env MODE=$m DIR=$D NAME=expo EXPO_ONLY=1 python box/family.py >> $D/expo_$m.log 2>&1 & done; wait
[ -f $D/expo_val.npz ] && [ -f $D/expo_final.npz ] || { say "k20 expo failed"; exit 1; }; say "k20 expo done"
[ -d $WT ] || git worktree add -q --detach $WT d874297
cd $WT; [ -e adx ] || ln -s $B/adx adx; cp $B/box/drivers/box6_peak.py .
python3 - <<P
p='mg_l15_driver.sh'; s=open(p).read()
if 'box6 local edit' not in s:
    s=s.replace('/usr/bin/time -v "\$PY"','"\$PY" $WT/box6_peak.py "\$PY"')
    s=s.replace('[ -x /usr/bin/time ] || { echo "MISSING /usr/bin/time"; bad=1; }','true  # box6 local edit (not committed): no GNU time here')
    open(p,'w').write(s)
p='mg_head.py'; s=open(p).read()
if 'SEED0' not in s:
    s=s.replace('        prm["seed"] = sd\n','        prm["seed"] = sd + int(os.environ.get("SEED0", 0))  # box6 local edit: seed offset\n'); open(p,'w').write(s)
P
git diff --stat
mkdir -p box/logs; BOX=$B VDIR=$B/$D VPRE=v_ FDIR=$B/$D ARMS="l15_l14h l15_l1l14" FINAL_ARMS="l15_l1" CP=22 NT=16 ARM_P=2 nohup bash mg_l15_driver.sh run > box/logs/box6_l15_run.out 2>&1 &
cd $B; bash box/drivers/box6_j22.sh $WT box/work/k20 box6_j18k20g6
