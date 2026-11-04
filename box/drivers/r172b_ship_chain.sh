#!/usr/bin/env bash
cd /home/dcvetkovic/work/nesto/Huawei-TechArena-2026
until grep -q R172B_TWIN_CACHES_DONE box/logs/r172b_twin_k24.log; do sleep 30; done
( [ -f box/work/r172b/k24_tw4/v_Xtr.npy ] && LEG=4 PRE=v_ .venv/bin/python -u box/box1_r172b_ship.py > box/logs/r172b_ship4.log 2>&1 ) &
( [ -f box/work/r172b/k24_tw7/final_Xtr.npy ] && LEG=7 PRE=final_ .venv/bin/python -u box/box1_r172b_ship.py > box/logs/r172b_ship7.log 2>&1 ) &
( until grep -q R172B_LEG6_DONE box/logs/r172b_twin_leg6.log; do sleep 30; done; [ -f box/work/r172b/k24_tw6/d6_Xtr.npy ] && LEG=6 PRE=d6_ .venv/bin/python -u box/box1_r172b_ship.py > box/logs/r172b_ship6.log 2>&1 ) &
wait; echo SHIP_CHAIN_DONE
