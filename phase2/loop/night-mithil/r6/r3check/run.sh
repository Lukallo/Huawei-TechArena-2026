#!/bin/bash
# Laptop timing check of the round-3 build (tk_venue_r3b = 9f94d04) on the real round-3 input. Read-only w.r.t. the repo.
set -u
D=/home/user/ta/data/r3in; T=/home/user/ta/r3check
date -u +"start %H:%M:%S"
python - <<'PY'
import pandas as pd, json, time
t=time.time(); D="/home/user/ta/data/r3in"
fl=pd.concat([pd.read_parquet(f"{D}/feedback_long.part{i}of4.parquet") for i in range(1,5)])
print("feedback_long rows", len(fl), list(fl.columns), round(time.time()-t,1),"s", flush=True)
fl=fl.sort_values(["timestamp","event_id"], kind="stable")
with open(f"{D}/feedback.jsonl","w") as f:
    for (e,u,ts), g in fl.groupby(["event_id","user_id","timestamp"], sort=False):
        c=g.loc[g.clicked==1,"itemID"]
        f.write(json.dumps({"event_id":e,"user_id":u,"timestamp":int(ts),"displayed_items":list(g.itemID),"clicked_item":(c.iloc[0] if len(c) else None)})+"\n")
print("feedback.jsonl written", round(time.time()-t,1),"s", flush=True)
PY
date -u +"jsonl done %H:%M:%S"
cd $T/tk && export VENUE_WORK=$T/work && time bash venue/solution/build_zip.sh $D - --out $T/model_r3base.zip > $T/build.log 2>&1; echo "build rc=$?"
date -u +"build done %H:%M:%S"
cd $T && python - <<'PY'
import zipfile,json
s='model_r3base.zip';d='model_r3.zip';zi=zipfile.ZipFile(s);zo=zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED)
cfg={'settings':{'reoffer_recent':2,'tie_decay':0,'warm_rule':'missdecay','new_user_item':'prev_round','warm_early_h':36}}
[zo.writestr(i, json.dumps(cfg) if i.filename=='config.json' else zi.read(i.filename)) for i in zi.infolist()]; zo.close(); print('ok', d, cfg)
PY
for z in model_r3base.zip model_r3.zip; do
  date -u +"check $z %H:%M:%S"
  CUDA_VISIBLE_DEVICES= timeout 900 python $T/tk/venue/solution/check_local.py $T/$z $D --timeout 240 --keep $T/keep_$z > $T/check_$z.log 2>&1; echo "check $z rc=$?"
done
date -u +"all done %H:%M:%S"
touch $T/DONE
