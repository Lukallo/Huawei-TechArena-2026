#!/usr/bin/env bash
# box2: wait for box1's l15_l14b3xm eval side (+ rows under either name), then build combo14b = combo14b kept + 0.07 f24 (no upload).
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in
for i in $(seq 1 240); do
  for f in l15_l14b3xm_ev l15_l14b3xm_Rev l15_l14b3_Rev; do [ -f $C/$f.npy ] || (cd $C && python3 ../Huawei-TechArena-2026/box/ghrel.py download box-results $f.npy >/dev/null 2>&1); done
  [ ! -f $C/l15_l14b3xm_Rev.npy ] && [ -f $C/l15_l14b3_Rev.npy ] && cp $C/l15_l14b3_Rev.npy $C/l15_l14b3xm_Rev.npy
  [ -f $C/l15_l14b3xm_ev.npy ] && [ -f $C/l15_l14b3xm_Rev.npy ] && break; sleep 60
done
.venv/bin/python -c "
import numpy as np; C='$C'; e=np.load(f'{C}/l15_l14b3xm_ev.npy').ravel(); r=np.load(f'{C}/l15_l14b3xm_Rev.npy')
assert len(e)==len(r) and np.isfinite(e).all() and len(np.unique(r))==len(r), (len(e), len(r)); print('l14b3xm ev OK', len(e))" > box/logs/box2_combo14b_wait.log 2>&1 || { echo "EXIT l14b3xm ev check" > box/logs/box2_combo14b.done; exit 1; }
until [ -f box/logs/box2_combo14a.done ]; do sleep 15; done
OFF=$C/fm_f24_va.npy:$C/fm_f24_ev.npy:0.07 bash box/drivers/box2_combo_off.sh combo14b box/work/box2_kept_combo14b.json
