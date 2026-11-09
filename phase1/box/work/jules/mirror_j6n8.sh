#!/usr/bin/env bash
cd /home/dcvetkovic/work/perftest/Huawei-TechArena-2026/box/work/jules && . ../../../.venv/bin/activate
for f in jules_clbu045n8_va.npy jules_clbu045n8_ev.npy jules_clbu045n8_d6.npy; do
  python ../../ghrel.py upload box-results-3 "$f" >/dev/null 2>&1
  (cd verify_j6n8 && python ../../../ghrel.py download box-results-3 "$f" >/dev/null 2>&1
   [ "$(md5sum "$f" | cut -c1-32)" = "$(md5sum "../$f" | cut -c1-32)" ] && echo "ok $f" || echo "MISMATCH $f")
done
