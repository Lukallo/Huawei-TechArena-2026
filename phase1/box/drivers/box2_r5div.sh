#!/usr/bin/env bash
# box2 round-5 diverse arm: combo13s + box6_r84s4 + R86 + R87 (val-only ADDs). Waits for the R86 / R87 val files (any of the
# candidate names), then runs p35.
cd "$(git rev-parse --show-toplevel)"; C=/home/dcvetkovic/work/perftest/combo_in
get() { for n in "$@"; do for s in va Rva; do [ -f $C/${n}_$s.npy ] || (cd $C && python3 ../Huawei-TechArena-2026/box/ghrel.py download box-results ${n}_$s.npy >/dev/null 2>&1); done; [ -f $C/${n}_va.npy ] && { echo $n; return; }; done; }
for i in $(seq 1 120); do
  A=$(get box4_r86b box4_r86); B=$(get box3_r87lr box3_r87_lr box3_r87)
  [ -n "$A" ] && [ -n "$B" ] && break; sleep 60
done
echo "R86=$A R87=$B" > box/logs/box2_r5div.arms
.venv/bin/python - "$A" "$B" <<'PY'
import json, sys, os, numpy as np
C="/home/dcvetkovic/work/perftest/combo_in"; G="box/work/box2_kept_r18p33.json"
k=json.load(open(G)); ph=[f for f in k if f['name']=='box6_r84s4'][0]
for n in sys.argv[1:]:
    if not n: continue
    rv=f"{C}/{n}_Rva.npy"
    if not os.path.exists(rv): rv=f"{C}/box6_r84s4_Rva.npy"            # pool va_rowidx order (same as R84's)
    a=np.load(f"{C}/{n}_va.npy").ravel(); assert len(a)==len(np.load(rv)), (n, len(a))
    k.append(dict(ph, name=n, val=f"{C}/{n}_va.npy", val_rows=rv))
json.dump(k, open('box/work/box2_kept_r18p35.json','w'), indent=1); print(len(k))
PY
KS=p35 bash box/drivers/box2_r18.sh
