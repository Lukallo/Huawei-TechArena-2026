#!/usr/bin/env bash
# R169 horizon test (vincent 09:42 prereg + box5 declared deviations): 4 arms x seeds 0-3, rg_params LightGBM 1200 rounds; seed 0 of every arm first.
set -uo pipefail; cd "$(dirname "$0")/../.."; . .venv/bin/activate; mkdir -p box/logs/r169
for s in 0 1 2 3; do for a in A B A0 B0; do echo "$a $s"; done; done | xargs -P ${PAR:-4} -L 1 bash -c '. .venv/bin/activate; ARM=$0 SEED=$1 NT=${NT:-12} python -u box/box5_r169.py > box/logs/r169/r169_${0}_s$1.log 2>&1'
python -u box/box5_r169_read.py > box/logs/box5_r169_read.log 2>&1; echo "R169 done $(date -u +%T)"
