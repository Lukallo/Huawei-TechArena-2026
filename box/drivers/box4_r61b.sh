#!/usr/bin/env bash
# box4 R61b: cold-user training-row weights in ONE GBDT family (box/box4_famw.py = box3_famx + RW) on box4's K24 cache, FEXTRA = G6,
# SEEDS 1,2, val only: control (no RW) + hlen:1, hlen:3, noimp:1, noimp:3. Then box5's evaluator (standalone, within-slate on
# h_len 0 / 1-4 / <=4 / 5+, pretest over combo13) for each arm vs the control.
#   nohup bash box/drivers/box4_r61b.sh > box/logs/box4_r61b.log 2>&1 &
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
D=box/work/k24; X=box/work/box4_g6x_val.npz
until [ -f box/work/box4/MNLG6S4_DONE ] || ! pgrep -u $USER -f "box4_mnlg6s4.sh" >/dev/null; do sleep 20; done
echo "=== R61b start $(date -u '+%F %T') UTC"
arm() { local N=$1 RWV=$2
  [ -f $D/fam_${N}_VAL_DONE ] || env ${RWV:+RW=$RWV} FEXTRA=$X MODE=val DIR=$D NAME=$N SEEDS=1,2 N_THREADS=18 \
    python box/drivers/box4_peak.py python box/box4_famw.py > box/logs/fam_${N}_val.log 2>&1; }
arm box4_k24g6w_ctl "" & p0=$!; arm box4_k24g6w_h1 hlen:1 & p1=$!; arm box4_k24g6w_h3 hlen:3 & p2=$!
arm box4_k24g6w_n1 noimp:1 & p3=$!; arm box4_k24g6w_n3 noimp:3 & p4=$!
wait $p0; wait $p1; wait $p2; wait $p3; wait $p4
for a in ctl h1 h3 n1 n3; do echo "-- $a"; grep -hE "RW |VAL |Maximum" box/logs/fam_box4_k24g6w_${a}_val.log | cut -c1-220; done
for a in h1 h3 n1 n3; do echo "== $a vs ctl"
  python box/box5_r58_eval.py $D/fam_box4_k24g6w_ctl_pva_bag.npy $D/fam_box4_k24g6w_ctl_Rva.npy \
    $D/fam_box4_k24g6w_${a}_pva_bag.npy $D/fam_box4_k24g6w_${a}_Rva.npy 2>&1 | tail -n 12; done
echo "== ctl alone over combo13"
python box/pretest.py --name box4_k24g6w_ctl --val $PWD/$D/fam_box4_k24g6w_ctl_pva_bag.npy --val-rows $PWD/$D/fam_box4_k24g6w_ctl_Rva.npy 2>&1 | tail -n 3
touch box/work/box4/R61B_DONE; echo "=== R61b done $(date -u '+%F %T') UTC"
