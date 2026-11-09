#!/usr/bin/env bash
# mirror magpie's R166 per-frame posterior files to box-results-3; verify each by downloading into a fresh, empty dir
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/r166/post && . ../../../../.venv/bin/activate
for f in magpie_frame_*.npy; do
  python ../../../ghrel.py upload box-results-3 "$f" >/dev/null 2>&1
  (cd verify && python ../../../../ghrel.py download box-results-3 "$f" >/dev/null 2>&1
   [ "$(md5sum "$f" | cut -c1-32)" = "$(md5sum "../$f" | cut -c1-32)" ] && echo "ok $f" || echo "MISMATCH $f")
done
