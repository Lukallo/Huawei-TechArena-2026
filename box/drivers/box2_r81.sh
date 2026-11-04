#!/usr/bin/env bash
# box2 R81: new-family ADDs to combo13s (val-only, placeholder ev). Waits for box1's R77/R78 val files (and uses osprey's
# R73f 4-seed file if present, else the 2-seed one). Arms: q1 r73f, q2 r77cat, q3 r78mnl, q4 j26k24r25, q5 all four.
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in
until [ -f box/logs/box2_r18p29.done ]; do sleep 10; done
for n in box1_r77cat box1_r78mnl box6_osp_r73f4; do for s in va Rva; do [ -f $C/${n}_$s.npy ] || (cd $C && python3 ../Huawei-TechArena-2026/box/ghrel.py download box-results ${n}_$s.npy >/dev/null 2>&1); done; done
mk() {   # mk ARM name...
  arm=$1; shift
  .venv/bin/python - "$arm" "$@" <<'PY'
import json, os, sys
C="/home/dcvetkovic/work/perftest/combo_in"; arm=sys.argv[1]; k=json.load(open('box/work/box2_kept_combo13s.json'))
ph=[f for f in k if f['name']=='box6_j26k24r18gs4'][0]
for n in sys.argv[2:]:
    assert os.path.exists(f"{C}/{n}_va.npy") and os.path.exists(f"{C}/{n}_Rva.npy"), n
    k.append({"name": n, "val": f"{C}/{n}_va.npy", "val_rows": f"{C}/{n}_Rva.npy", "ev": ph["ev"], "ev_rows": ph["ev_rows"], "w": 8.0, "note": "VAL-ONLY add"})
json.dump(k, open(f'box/work/box2_kept_r18{arm}.json', 'w'), indent=1); print(arm, len(k))
PY
}
R73=box6_osp_r73f; [ -f $C/box6_osp_r73f4_va.npy ] && R73=box6_osp_r73f4
RUN="q1"; mk q1 $R73
mk q4 box1_j26k24r25 && RUN="$RUN q4"
ALL="$R73 box1_j26k24r25"
for n in box1_r77cat box1_r78mnl; do
  for i in $(seq 1 40); do [ -f $C/${n}_va.npy ] && [ -f $C/${n}_Rva.npy ] && break; (cd $C && for s in va Rva; do python3 ../Huawei-TechArena-2026/box/ghrel.py download box-results ${n}_$s.npy >/dev/null 2>&1; done); sleep 30; done
done
[ -f $C/box1_r77cat_va.npy ] && mk q2 box1_r77cat && RUN="$RUN q2" && ALL="$ALL box1_r77cat"
[ -f $C/box1_r78mnl_va.npy ] && mk q3 box1_r78mnl && RUN="$RUN q3" && ALL="$ALL box1_r78mnl"
mk q5 $ALL && RUN="q5 $RUN"
echo "arms: $RUN (all = $ALL)" > box/logs/box2_r81.arms
KS="$RUN" bash box/drivers/box2_r18.sh
echo done > box/logs/box2_r81.done
