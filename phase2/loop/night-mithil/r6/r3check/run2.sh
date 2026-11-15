#!/bin/bash
# Stand-in model trained on the last 660k of 2.0M round-3 events (the full build is OOM-killed at 15 GB);
# check_local then runs on the FULL round-3 input (400k rows, full 573 MB feedback.jsonl), which is what inference costs.
set -u
T=/home/user/ta/r3check; D=/home/user/ta/data/r3in
date -u +"build start %H:%M:%S"
cd $T/tk && export VENUE_WORK=$T/work2 && python /home/user/ta/r3check/mt.py bash venue/solution/build_zip.sh /home/user/ta/data/r3small - --out $T/model_r3base.zip > $T/build2.log 2> $T/build2.time; echo "build rc=$?"
grep -E "^MT " $T/build2.time
date -u +"build done %H:%M:%S"
cd $T && python - <<'PY'
import zipfile,json
s='model_r3base.zip';d='model_r3.zip';zi=zipfile.ZipFile(s);zo=zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED)
cfg={'settings':{'reoffer_recent':2,'tie_decay':0,'warm_rule':'missdecay','new_user_item':'prev_round','warm_early_h':36}}
[zo.writestr(i, json.dumps(cfg) if i.filename=='config.json' else zi.read(i.filename)) for i in zi.infolist()]; zo.close(); print('ok', d)
PY
for z in model_r3.zip model_r3base.zip; do
  date -u +"check $z %H:%M:%S"
  CUDA_VISIBLE_DEVICES= python /home/user/ta/r3check/mt.py timeout 900 python $T/tk/venue/solution/check_local.py $T/$z $D --timeout 240 > $T/check_$z.log 2> $T/check_$z.time; echo "check $z rc=$?"
  grep -E "^MT " $T/check_$z.time
done
date -u +"all done %H:%M:%S"; touch $T/DONE2
