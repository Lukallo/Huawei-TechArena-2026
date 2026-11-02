#!/usr/bin/env bash
cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
. tools/loop/fm_ramgate.sh
run selftest_a logs_feinmaster/selftest_a.log 0.5 "$PY" -c "import numpy as np; a=np.ones((60_000_000,)); print('ok', a.sum())"
run selftest_a logs_feinmaster/selftest_a.log 0.5 "$PY" -c "print('should be skipped')"
echo "$(date +%T) DRIVER0 finished"
