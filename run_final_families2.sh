#!/usr/bin/env bash
# Third in the sequence (one heavy pipeline at a time for RAM): K16 WARM+TARGETS=all+SPHFIT after the nets job.
set -u; cd "$(dirname "$0")"
until grep -q "NETS_DONE" logs_pt2/nets_tsf.out 2>/dev/null; do sleep 60; done
bash run_final_families.sh 16
