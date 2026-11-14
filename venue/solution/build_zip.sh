#!/usr/bin/env bash
# venue/solution/build_zip.sh DATA_DIR [EXTRA_EVENTS|-] [--out model.zip] [--fast] [--from BUNDLE] [--set k=v ...]
# venue-v2 (organisers' format): writes model.zip with EVERYTHING AT THE ZIP ROOT: solution.py (predict(data_dir,
# batch_size) generator, plain lane A over valid items), the lane A native model (model_meta.json, model_state.npz,
# model_gbdt_*.txt), offer.py / venue_offer.py / toolkit (inference code), item_ids.json, popular.json, config.json
# and MANIFEST.md5. No requirements.txt: the scoring image has no install step (organisers' README); nothing is vendored.
# TRAIN IN THE SCORING IMAGE'S PYTHON: common.sh picks /opt/techarena/venvs/torch/bin/python when it exists, so the
# LightGBM text model is written by the same lightgbm that loads it. The versions are printed and go into MANIFEST.
#   DATA_DIR      the round folder (catalog.csv, x_pred.csv, event JSONL, round_config.json); read-only is fine
#   EXTRA_EVENTS  more event JSONL (file or folder, e.g. an older release) for training; "-" = none
#   --fast        300 boosting rounds at training
#   --from B      reuse the native model files of an earlier venue/build.py bundle B instead of training
#   --set k=v     (repeatable) a solution.py SETTINGS key, e.g. --set cold_k=20: goes into config.json, MANIFEST, final line
# Training goes through venue/build.py r2 (checkpointed in $VENUE_WORK/ckpt: same data + code = no retrain).
# Then:  python venue/solution/check_local.py model.zip DATA_DIR      (must end CHECK PASS)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/../common.sh"                 # REPO, WORK, PY (VENUE_PY / venv / python3), thread caps, TMPDIR
[ $# -ge 1 ] || { sed -n '2,15p' "$0"; exit 2; }
DATA="$1"; shift
EXTRA="-"
[ $# -ge 1 ] && [ "${1#--}" = "$1" ] && { EXTRA="$1"; shift; }
[ $# -ge 1 ] && [ "${1#--}" = "$1" ] && { echo "note: '$1' ignored (no team label any more: policy is plain laneA)"; shift; }
OUT="$PWD/model.zip"; FAST=""; FROM=(); SETS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --fast) FAST="--fast"; shift;;
    --from) FROM=(--from "$2"); shift 2;;
    --set) [ $# -ge 2 ] || { echo "!! build_zip: --set needs key=value"; exit 2; }; SETS+=("$2"); shift 2;;
    --policy) echo "note: --policy $2 ignored (fixed to laneA)"; shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
# --set: check every key against solution.py SETTINGS (parsed with ast, nothing imported) and type the value like
# the default, BEFORE any heavy work. Prints one JSON object (e.g. {"cold_k": 20}); a !! line + exit 2 otherwise.
SETJSON="{}"; SETMSG=""
if [ ${#SETS[@]} -gt 0 ]; then
  SETJSON="$("$PY" - "$HERE/solution.py" "${SETS[@]}" <<'EOF'
import ast, json, math, sys
tree = ast.parse(open(sys.argv[1]).read())
consts, node = {}, None
for st in tree.body:
    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
        if st.targets[0].id == "SETTINGS":
            node = st.value
        else:
            try:
                consts[st.targets[0].id] = ast.literal_eval(st.value)
            except Exception:
                pass
if not isinstance(node, ast.Dict):
    print("!! build_zip --set: no SETTINGS dict found in " + sys.argv[1]); sys.exit(2)
defaults = {}
for k, v in zip(node.keys, node.values):
    defaults[ast.literal_eval(k)] = consts.get(v.id) if isinstance(v, ast.Name) else ast.literal_eval(v)
out = {}
for kv in sys.argv[2:]:
    k, eq, txt = kv.partition("=")
    k = k.strip()
    if not eq:
        print(f"!! build_zip --set {kv!r}: want key=value"); sys.exit(2)
    if k not in defaults:
        print(f"!! build_zip --set {kv!r}: unknown key (one of: {', '.join(defaults)})"); sys.exit(2)
    d = defaults[k]
    try:
        if isinstance(d, bool):
            if txt.strip().lower() not in ("1", "0", "true", "false"):
                raise ValueError("want true/false/1/0")
            val = txt.strip().lower() in ("1", "true")
        elif isinstance(d, int):
            val = int(txt)
        elif isinstance(d, float):
            val = float(txt)
            if not math.isfinite(val):
                raise ValueError("not finite")
        elif isinstance(d, str):
            val = txt
        else:
            raise ValueError(f"default {d!r} has no simple type")
    except ValueError as e:
        print(f"!! build_zip --set {kv!r}: value must be a {type(d).__name__} like the default {d!r} ({e})"); sys.exit(2)
    out[k] = val
print(json.dumps(out))
EOF
)" || { printf '%s
' "$SETJSON"; exit 2; }
  SETMSG="  settings $SETJSON"
  echo "== build_zip: --set $SETJSON"
fi
T0=$(date +%s)
mkdir -p "$(dirname "$OUT")"; OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
SW="$WORK/solution/$(printf %s "$OUT" | md5sum | cut -c1-8)"
rm -rf "$SW"; mkdir -p "$SW"
PREP=(); [ "$EXTRA" != "-" ] && PREP+=(--events "$EXTRA")
echo "== build_zip: data $DATA extra events $EXTRA -> $OUT (work $SW)"
"$PY" "$HERE/prepare.py" "$DATA" "$SW/market" "$SW/extras" "${PREP[@]}" || { echo "== build_zip: PREPARE FAILED"; exit 1; }
VENUE_WORK="$WORK" "$PY" "$REPO/venue/build.py" r2 "$SW/market" "$SW/bundle" $FAST "${FROM[@]}" \
  || { echo "== build_zip: TRAINING FAILED"; exit 1; }
ST="$SW/stage"; mkdir -p "$ST/toolkit"
cp "$HERE/solution.py" "$ST/"
cp "$REPO/venue/agents/venue_offer.py" "$REPO/phase2/offer/offer.py" "$ST/"
cp "$REPO/toolkit/__init__.py" "$REPO/toolkit/gbdt.py" "$ST/toolkit/"
cp "$SW/bundle/model_meta.json" "$SW/bundle/model_state.npz" "$ST/"
cp "$SW/bundle"/model_gbdt_* "$ST/" 2>/dev/null
cp "$SW/extras/item_ids.json" "$SW/extras/popular.json" "$SW/extras/item_ctr.json" "$ST/"
"$PY" - "$ST" "$SW" "$REPO" "$SETJSON" <<'EOF' || { echo "== build_zip: ASSEMBLE FAILED"; exit 1; }
import hashlib, json, os, subprocess, sys
st, sw, repo = sys.argv[1:4]
sets = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}   # --set values ({} = defaults)
json.dump({"settings": sets}, open(os.path.join(st, "config.json"), "w"), indent=1)
import lightgbm, numpy
try:
    import pandas
    pdv = pandas.__version__
except ImportError:
    pdv = None
# inference needs numpy + lightgbm + the standard library only (pandas / polars / pyarrow optional, guarded)
try:
    git = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
except Exception:
    git = "unknown"
prep = json.load(open(os.path.join(sw, "extras", "prep.json")))
build = json.load(open(os.path.join(sw, "bundle", "BUILD.json")))
lines = []
for root, _, fs in os.walk(st):
    for f in sorted(fs):
        p = os.path.join(root, f)
        lines.append(f"{hashlib.md5(open(p, 'rb').read()).hexdigest()}  {os.path.relpath(p, st)}")
built = {"python": sys.version.split()[0], "python_path": sys.executable, "numpy": numpy.__version__,
         "lightgbm": lightgbm.__version__, "pandas": pdv}
print("TRAINED WITH " + " ".join(f"{k}={v}" for k, v in built.items()), flush=True)
if not sys.executable.startswith("/opt/techarena/venvs/torch/"):
    print("!! not the VM torch venv: on the VM the model must be trained there (version parity)", flush=True)
info = {"format": "venue-v2.1", "git": git, "policy": "laneA", "built_with": built,
        "prep": {k: prep[k] for k in ("catalog_items", "catalog_id_kind", "history_rows", "users", "items_dense",
                                       "clicks", "catalog_cols")},
        "events": {k: prep["events"][k] for k in ("events", "duplicates", "bad_lines", "cols")},
        "train": build.get("timings"), "history_md5": prep["history_md5"]}
if sets:                                   # only with --set: a default build keeps the old MANIFEST bytes
    info["settings"] = sets
open(os.path.join(st, "MANIFEST.md5"), "w").write("\n".join(lines) + "\n# " + json.dumps(info, default=str) + "\n")
print("manifest:", json.dumps(info, default=str))
EOF
rm -f "$OUT.tmp"
(cd "$ST" && zip -q -r -X "$OUT.tmp" .) || { echo "== build_zip: ZIP FAILED"; exit 1; }
mv -f "$OUT.tmp" "$OUT"
md5sum "$OUT" > "$OUT.md5"
echo "== build_zip: $(cat "$OUT.md5")  $(du -h "$OUT" | cut -f1)  in $(( $(date +%s) - T0 ))s$SETMSG"
echo "   next: $PY $HERE/check_local.py $OUT $DATA"
