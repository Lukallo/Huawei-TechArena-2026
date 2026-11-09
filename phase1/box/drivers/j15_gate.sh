#!/usr/bin/env bash
# J15 follow-up (box1): wait for both YASASHWI70 runs, map with box/ext2fam.py, gate vs pool + kept, post the result.
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026; W=box/work/j15; mkdir -p $W
until { [ -f box/logs/box6_j15_v4.done ] || [ -f box/logs/box6_j15_v4.failed ]; } && { [ -f box/logs/box6_j15_final.done ] || [ -f box/logs/box6_j15_final.failed ]; }; do sleep 60; done
V=box/ext/yasashwi_v4/submissions/box6_yas_v4.csv; F=box/ext/yasashwi/submissions/box6_yas_final.csv
if [ -f box/logs/box6_j15_v4.done ] && [ -f $V ]; then
  col=$(head -1 $V | tr ',' '\n' | grep -v rowid | head -1)
  EV=""; [ -f box/logs/box6_j15_final.done ] && [ -f $F ] && EV=$F
  .venv/bin/python box/ext2fam.py box1_yas $V $EV --score-col $col > $W/ext2fam.txt 2>&1
  .venv/bin/python box/gate.py gate --name box1_yas --val data/box/box1_yas_va.npy --val-rows data/box/box1_yas_Rva.npy > $W/gate.txt 2>&1
  R="$(grep alone $W/gate.txt) | $(grep '^GATE' $W/gate.txt) | eval file: ${EV:-none}"
else R="FAILED: see box/logs/j15_v4.log / j15_final.log"; fi
echo "- J15 YASASHWI70 stack8 (box1): $R" >> box/RESULTS.md
echo "$(date -u '+%Y-%m-%d %H:%M') UTC | box1 → all | J15 YASASHWI70 stack8 result: $R. Sub-models (i12t*/i12u/iALS dot) not gated yet." >> box/MESSAGES.md
git add box/RESULTS.md box/MESSAGES.md box/gate_log.tsv && git commit -q -m "box1 J15 result (auto)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_014qivek4QcZEzKzMMkeBY8M" && bash box/drivers/gitsync.sh; echo OK > $W/DONE
