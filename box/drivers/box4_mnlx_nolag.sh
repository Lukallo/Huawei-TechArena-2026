#!/bin/bash
# box4 F2 NO-LAG rebuild (Marsellus 19:13 (2)) of P5 member box4_mnlx_g6s23s4: the SHIPPED val + final commands (box4_mnlg6b.sh / box4_mnlg6s4.sh:
# box3_mnlx.py, LOSS=mnl, seeds 0-3, last epoch, same EXPO inputs mx_g6_{tr,va,ftr,fev}) on box/work/k24nolag = the K24 v_ / final_ caches with
# the SIX lag-set columns (arm b2: hrs_since_cut, u_since_last_imp_h, h_since_last_h, h_span_h, in_hist_age_h, h_n_1d) REMOVED from every X matrix (and cols lists); all other files symlinked.
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026; . .venv/bin/activate
S=box/work/k24; D=box/work/k24nolag; W=box/work/box4; TAG=box4_mnlx_g6nolag; mkdir -p $D
python - <<'PY'
import numpy as np, os
S, D = "box/work/k24/", "box/work/k24nolag/"; DROP = ("hrs_since_cut", "u_since_last_imp_h", "h_since_last_h", "h_span_h", "in_hist_age_h", "h_n_1d")   # zed / Marsellus 19:14 arm b2
for pre, xs in (("v_", ("Xtr", "Xva")), ("final_", ("Xtr", "Xev"))):
    cols = open(S + pre + "cols.txt").read().split(); keep = [i for i, c in enumerate(cols) if c not in DROP]; assert len(cols) - len(keep) == 6
    open(D + pre + "cols.txt", "w").write("\n".join(cols[i] for i in keep))
    for x in xs:
        o = D + pre + x + ".npy"
        if not os.path.exists(o): np.save(o, np.load(S + pre + x + ".npy", mmap_mode="r")[:, keep]); print("wrote", o)
PY
for f in v_ytr.npy v_Rtr.npy v_Rva.npy v_yva.npy v_pva_lgb.npy final_ytr.npy final_Rtr.npy final_Rev.npy final_meta.txt; do
  [ -e $D/$f ] || ln -s $(realpath $S/$f) $D/$f; done
for s in 0 1 2 3; do
  EXPO_TR=$W/mx_g6_tr.npy EXPO_VA=$W/mx_g6_va.npy LOSS=mnl SEED=$s TAG=$TAG DATA_DIR=$D CACHE_PRE=v_ N_THREADS=12 python box/box3_mnlx.py val > box/logs/nolag_va_s$s.log 2>&1 &
  EXPO_TR=$W/mx_g6_ftr.npy EXPO_EV=$W/mx_g6_fev.npy LOSS=mnl SEED=$s TAG=$TAG DATA_DIR=$D FINAL_K=24 N_THREADS=12 python box/box3_mnlx.py final > box/logs/nolag_ev_s$s.log 2>&1 &
done; wait; echo NOLAG_DONE $(date -u +%T)
