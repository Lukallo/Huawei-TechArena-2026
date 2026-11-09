#!/usr/bin/env bash
# box5 gate wrapper (copy of box4_gate.sh; appends to the shared box/gate_log.tsv): run box/gate.py against pool + a GIVEN kept json (never the live box/kept.json), in a scratch dir.
#   bash box/drivers/box5_gate.sh KEPT.json gate --name N --val ABS.npy --val-rows ABS.npy
# Kept json paths must be absolute. Gate lines are appended to box/gate_log.tsv.
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd -P); K=$(readlink -f "$1"); shift
S=$(mktemp -d "${TMPDIR:-/tmp}/box5_gate.XXXXXX"); mkdir -p $S/box
ln -s $R/adx $S/adx; ln -s $R/data $S/data; cp $R/box/gate.py $S/box/; cp "$K" $S/box/kept.json
touch $R/box/gate_log.tsv; ln -s $R/box/gate_log.tsv $S/box/gate_log.tsv
cd $S && "$R/.venv/bin/python" box/gate.py "$@"; rc=$?
rm -rf $S; exit $rc
