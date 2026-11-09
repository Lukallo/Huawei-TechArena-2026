#!/usr/bin/env bash
# Best current build (2 Nov): L31 bagged-probit Caruana-48 over pool + ALL kept families (8), with L31/L33 honest tables
# and paired L19 SE vs box_r7joint_refit.csv (board 0.831780). Marker box/work/l31all/DONE
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; mkdir -p box/work/l31all
.venv/bin/python -u tools/loop/mg_l31_blendbake.py --fams all --recipe bag48_probit_all --write --force-write \
  --out-csv box_best_2nov.csv --work box/work/l31all --out-md box/l31all_blendbake.md --risk-md box/l33all_refit_risk.md \
  --jobs 40 > box/logs/best_2nov.log 2>&1
echo $? > box/work/l31all/DONE
