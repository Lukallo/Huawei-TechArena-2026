#!/usr/bin/env bash
# gate every GRID B f24 file (va side, pool order) as a SWAP for fm_f24 on P5 (select {0,1} / confirm {2,3}); one gate run per 4 files.
set -e; cd "$(dirname "$0")/../.."; . .venv/bin/activate
until grep -q "=== gridB done" box/logs/box4_gridB.log; do sleep 30; done
L=""; for f in box/work/gridB/bua*/r101_f24_*.npy; do t=$(basename $(dirname $f)); L="$L,$t:$PWD/$f"; done; L=${L#,}
echo "files: $(echo $L | tr ',' '\n' | wc -l)"
echo $L | tr ',' '\n' | split -l 4 - /tmp/gridB_chunk_ 2>/dev/null || true
for c in /tmp/gridB_chunk_*; do F=$(paste -sd, $c); BASE=P5 FILES=$F python -u box/box4_r146_swap.py 2>&1 | grep -E "SWAP" & done; wait; rm -f /tmp/gridB_chunk_*
echo "=== gridB gate done"
