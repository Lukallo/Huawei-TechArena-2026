#!/usr/bin/env bash
# box1: seed-bag Wolf's W6b (wolf_logitpp.py SA=0.5, box1-path port): per MODE, SEED 0 first (builds the joint-MAP cache + reproduces
# wolf's file), then SEEDS 1-4 in parallel (only the posterior IS sampling depends on SEED).
cd "$(dirname "$0")/../.."; P=.venv/bin/python; S=box/work/w6b/w6b_box1.py
run() { m=$1; s=$2; env MODE=$m SA=0.5 SEED=$s SFX=_s$s JSFX= NT=12 $P -u $S > box/logs/w6b_${m}_s$s.log 2>&1; }
for m in va ev; do ( run $m 0; for s in 1 2 3 4; do run $m $s & done; wait ) & done; wait
touch box/work/w6b/DONE
