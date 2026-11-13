#!/usr/bin/env bash
# venue/solution/build_zip.sh DATA_DIR [RELEASED|-] [TEAM|-] [--out model.zip] [--policy laneA|mask|maskx] [--fast]
#                                      [--own-only] [--from BUNDLE]
# venue-v2: the organisers' format. Writes model.zip = solution.py (predict(data_dir, batch_size) generator) + the
# lane A native model + item map / popularity / baked mask + config.json + requirements.txt + MANIFEST.md5.
#   DATA_DIR   the round folder (catalog.csv, x_pred.csv, feedback, round_config.json); columns via solution.py COLS
#   RELEASED   released feedback (file or folder; release=all: every team's rows) for mask / maskx; "-" = DATA_DIR's
#   TEAM       our label in the feedback team column; "-" = none (nothing baked; laneA needs none)
#   --policy   laneA (DEFAULT, plain lane A best) | mask | maskx  (config.json; solution.py SETTINGS["policy"])
#   --fast     k=20 / 300 boosting rounds at training
#   --from B   reuse the native model files of an earlier venue/build.py bundle B instead of training
# Training goes through venue/build.py r2 (checkpointed in $VENUE_WORK/ckpt: same data + code = no retrain).
# Then run:  python venue/solution/check_local.py model.zip DATA_DIR      (must end CHECK PASS)
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/../common.sh"                 # REPO, WORK, PY (VENUE_PY / venv / python3), thread caps, TMPDIR
[ $# -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
DATA="$1"; shift
RELEASED="-"; TEAM="-"
[ $# -ge 1 ] && [ "${1#--}" = "$1" ] && { RELEASED="$1"; shift; }
[ $# -ge 1 ] && [ "${1#--}" = "$1" ] && { TEAM="$1"; shift; }
OUT="$PWD/model.zip"; POLICY=laneA; FAST=""; OWN=""; FROM=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --policy) POLICY="$2"; shift 2;;
    --fast) FAST="--fast"; shift;;
    --own-only) OWN="--own-only"; shift;;
    --from) FROM=(--from "$2"); shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
case "$POLICY" in laneA|mask|maskx) ;; greedy) POLICY=laneA;; *) echo "--policy laneA|mask|maskx, got $POLICY"; exit 2;; esac
T0=$(date +%s)
mkdir -p "$(dirname "$OUT")"; OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
SW="$WORK/solution/$(printf %s "$OUT" | md5sum | cut -c1-8)"
rm -rf "$SW"; mkdir -p "$SW"
PREP=(); [ "$RELEASED" != "-" ] && PREP+=(--released "$RELEASED"); [ "$TEAM" != "-" ] && PREP+=(--team "$TEAM")
[ -n "$OWN" ] && PREP+=("$OWN")
echo "== build_zip: data $DATA released $RELEASED team $TEAM policy $POLICY -> $OUT (work $SW)"
"$PY" "$HERE/prepare.py" "$DATA" "$SW/market" "$SW/extras" "${PREP[@]}" || { echo "== build_zip: PREPARE FAILED"; exit 1; }
VENUE_WORK="$WORK" "$PY" "$REPO/venue/build.py" r2 "$SW/market" "$SW/bundle" $FAST "${FROM[@]}" \
  || { echo "== build_zip: TRAINING FAILED"; exit 1; }
ST="$SW/stage"; mkdir -p "$ST/toolkit"
cp "$HERE/solution.py" "$ST/"
cp "$REPO/venue/agents/venue_offer.py" "$REPO/venue/agents/venue_policy.py" "$REPO/phase2/offer/offer.py" "$ST/"
cp "$REPO/toolkit/__init__.py" "$REPO/toolkit/gbdt.py" "$ST/toolkit/"
cp "$SW/bundle/model_meta.json" "$SW/bundle/model_state.npz" "$ST/"
cp "$SW/bundle"/model_gbdt_* "$ST/" 2>/dev/null
cp "$SW/extras/item_ids.json" "$SW/extras/popular.json" "$SW/extras/masked.json" "$ST/"
"$PY" - "$ST" "$POLICY" "$TEAM" "$SW" "$REPO" <<'EOF' || { echo "== build_zip: ASSEMBLE FAILED"; exit 1; }
import hashlib, json, os, subprocess, sys
st, policy, team, sw, repo = sys.argv[1:6]
json.dump({"settings": {"policy": policy, "team_label": None if team == "-" else team}},
          open(os.path.join(st, "config.json"), "w"), indent=1)
import lightgbm, numpy, polars
# the H100 image may already have these; pip skips what is installed (install time is not counted)
open(os.path.join(st, "requirements.txt"), "w").write(
    f"numpy>=1.24\npolars>=0.20\nlightgbm>=4.0\n")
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
info = {"format": "venue-v2", "git": git, "policy": policy, "team_label": team, "built_with": {
        "numpy": numpy.__version__, "polars": polars.__version__, "lightgbm": lightgbm.__version__,
        "python": sys.version.split()[0]}, "prep": {k: prep[k] for k in ("catalog_items", "feedback_rows",
        "history_rows", "users", "items_dense", "clicks", "mask", "feedback_cols", "catalog_cols")},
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
