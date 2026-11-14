#!/bin/bash
# mk.sh NAME 'SETTINGS_JSON'  -> zips/NAME.zip (base.zip with config.json settings replaced)
W="$(cd "$(dirname "$0")" && pwd)"; n="$1"; rm -rf "$W/st_$n"; mkdir -p "$W/st_$n"; cd "$W/st_$n" && unzip -q "$W/zips/base.zip"
python - "$2" <<'PY'
import json,sys
json.dump({"settings": json.loads(sys.argv[1])}, open("config.json","w"), indent=1)
PY
rm -f "$W/zips/$n.zip"; zip -q -r -X "$W/zips/$n.zip" . ; cd "$W"; rm -rf "$W/st_$n"
