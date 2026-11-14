#!/usr/bin/env bash
# venue/solution/build_zip.sh DATA_DIR [EXTRA_EVENTS|-] [--out model.zip] [--fast] [--from BUNDLE]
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
# Training goes through venue/build.py r2 (checkpointed in $VENUE_WORK/ckpt: same data + code = no retrain).
# Then:  python venue/solution/check_local.py model.zip DATA_DIR      (must end CHECK PASS)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/../common.sh"                 # REPO, WORK, PY (VENUE_PY / venv / python3), thread caps, TMPDIR
[ $# -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
DATA="$1"; shift
EXTRA="-"
[ $# -ge 1 ] && [ "${1#--}" = "$1" ] && { EXTRA="$1"; shift; }
[ $# -ge 1 ] && [ "${1#--}" = "$1" ] && { echo "note: '$1' ignored (no team label any more: policy is plain laneA)"; shift; }
OUT="$PWD/model.zip"; FAST=""; FROM=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --fast) FAST="--fast"; shift;;
    --from) FROM=(--from "$2"); shift 2;;
    --policy) echo "note: --policy $2 ignored (fixed to laneA)"; shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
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
cp "$HERE/bestresp.py" "$ST/"                                   # reoffer_recent 4 (best response); unused otherwise
[ -f "$HERE/own_prev.json" ] && cp "$HERE/own_prev.json" "$ST/" # our previous-round offers by event_id
cp "$REPO/venue/agents/venue_offer.py" "$REPO/phase2/offer/offer.py" "$ST/"
cp "$REPO/toolkit/__init__.py" "$REPO/toolkit/gbdt.py" "$ST/toolkit/"
cp "$SW/bundle/model_meta.json" "$SW/bundle/model_state.npz" "$ST/"
cp "$SW/bundle"/model_gbdt_* "$ST/" 2>/dev/null
cp "$SW/extras/item_ids.json" "$SW/extras/popular.json" "$SW/extras/item_ctr.json" "$ST/"
"$PY" - "$ST" "$SW" "$REPO" <<'EOF' || { echo "== build_zip: ASSEMBLE FAILED"; exit 1; }
import hashlib, json, os, subprocess, sys
st, sw, repo = sys.argv[1:4]
json.dump({"settings": {}}, open(os.path.join(st, "config.json"), "w"), indent=1)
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
open(os.path.join(st, "MANIFEST.md5"), "w").write("\n".join(lines) + "\n# " + json.dumps(info, default=str) + "\n")
print("manifest:", json.dumps(info, default=str))
EOF
rm -f "$OUT.tmp"
(cd "$ST" && zip -q -r -X "$OUT.tmp" .) || { echo "== build_zip: ZIP FAILED"; exit 1; }
mv -f "$OUT.tmp" "$OUT"
md5sum "$OUT" > "$OUT.md5"
echo "== build_zip: $(cat "$OUT.md5")  $(du -h "$OUT" | cut -f1)  in $(( $(date +%s) - T0 ))s"
echo "   next: $PY $HERE/check_local.py $OUT $DATA"
