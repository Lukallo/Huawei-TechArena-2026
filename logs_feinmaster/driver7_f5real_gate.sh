#!/usr/bin/env bash
# fm-executor F5 real: per-k vs pop fits on lsphfit vectors, residual gates, then fm_gate (waits for driver6's lsphfit)
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
while [ ! -f logs_feinmaster/done/lsph_k24_d4 ]; do grep -q FAILED logs_feinmaster/driver6_f5real.out && exit 1; sleep 30; done
run f5_real logs_feinmaster/fm_f5_real.log 3 "$PY" fm_peak.py "$PY" -u fm_f5_real.py || exit 1
run gate_f5r logs_feinmaster/gate_f5r.log 1.5 "$PY" -u tools/loop/fm_gate.py f5r:data/fm_f5r_va.npy:data/fm_pool_rva.npy
echo "$(date +%T) DRIVER7 finished"
