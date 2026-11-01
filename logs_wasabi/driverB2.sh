#!/usr/bin/env bash
# loop-wasabi Track B: W6 level (b). Sphere refits at VAL_DAY=4 K24 with context weight k^DUP_P (copy wasabi_w6_sphfit.py),
# same flags as driver1's prod fit; p=1 is an A/A control vs data/sphfit_c1737676800_k24_prod.npy. Then the paired report.
cd /c/Users/shaur/Documents/Huawei_hackathon/wasabi
. tools/loop/wasabi_ramgate.sh
PY=/c/Python314/python.exe; C=1737676800
for P in 1 0.5 0; do
  run wasabi_w6_sph_p$P logs_wasabi/w6_sph_p$P.log 2.5 DUP_P=$P VAL_DAY=4 K_SVD=24 N_THREADS=4 $PY logs_wasabi/peakrun.py \
    $PY wasabi_w6_sphfit.py --lr 0.001 --dev random --patience 3 --epochs 40 --tag _w6p$P
done
run wasabi_w6_report logs_wasabi/w6_report.log 2.0 VAL_DAY=4 K_SVD=24 $PY logs_wasabi/peakrun.py $PY wasabi_w6_report.py \
  data/sphfit_c${C}_k24_prod.npy:1 data/sphfit_c${C}_k24_w6p1.npy:1 data/sphfit_c${C}_k24_w6p0.5.npy:0.5 \
  data/sphfit_c${C}_k24_w6p0.5.npy:1 data/sphfit_c${C}_k24_prod.npy:0.5 data/sphfit_c${C}_k24_w6p0.npy:0
echo "$(date +%T) driverB2 finished"
