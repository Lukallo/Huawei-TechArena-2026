#!/usr/bin/env bash
# box2: reproducibility zip for an a2-form combo file (box3 J11b manifest). Usage (repo root):
#   bash box/box2_repro_zip.sh <tag> <kept.json> <csv>     e.g. combo8 box/work/box2_kept_combo8.json box2_a2_combo8.csv
# -> box2_<tag>_repro.zip: kept.json (+ md5 of every family file), meta.json (full-val Caruana-48 weights, all nonzero,
#    in-sample val), <tag>_va.npy (pool va_rowidx order) + va_rowidx.npy, the a2parts (a1terms/j14cen va/ev, from
#    agent-exchange/2026-11-02_nihal-to-box_a2-parts.zip on main), the box2 scripts, the exact commands + commit, and the
#    export log (eval rebuild vs <csv>: max |d| and rank corr).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
TAG=$1; KEPT=$2; CSV=$3; W=../fm2/repro_$TAG; rm -rf $W; mkdir -p $W
OMP_NUM_THREADS=4 .venv/bin/python -u box/box2_combo_va.py $W $TAG=$KEPT:$CSV > $W/export.log 2>&1
grep -q EXPORT_OK $W/export.log || { echo "export failed ($W/export.log)"; exit 1; }
cp $KEPT $W/kept.json
.venv/bin/python - "$KEPT" > $W/md5.tsv <<'EOF'
import hashlib, json, sys
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
print("family\tfield\tpath\tmd5")
for f in json.load(open(sys.argv[1])):
    for k in ("val", "val_rows", "ev", "ev_rows"):
        print(f"{f['name']}\t{k}\t{f[k]}\t{md5(f[k])}")
EOF
mkdir -p $W/a2parts && cp ../fm2/a2parts/{a1terms,j14cen}_{va,ev}.npy $W/a2parts/
cp box/box2_combo.py box/box2_combo_va.py box/box2_repro_zip.sh $W/
md5sum $CSV > $W/csv.md5
{ echo "python: $(.venv/bin/python -V 2>&1)"; echo "os: $(uname -srm)"; echo "## pip freeze"; .venv/bin/pip freeze; } > $W/env.txt
cat > $W/COMMANDS.md <<EOF
# $TAG reproduction (box2, claude-dev@$(git rev-parse --short HEAD))
- CSV: $CSV, md5 $(cut -d' ' -f1 $W/csv.md5)
- a2parts: agent-exchange/2026-11-02_nihal-to-box_a2-parts.zip on main (feinmaster JOB-feinmaster-2; R = a1terms, J = j14cen), g = 0.105
- base pool: adx/pool_rg/pool_r6_rg.npz (setup.sh), md5 $(md5sum adx/pool_rg/pool_r6_rg.npz | cut -d' ' -f1)
- form: probit(rank(Caruana-48 full-val refit blend of pool + kept.json, gate.py rank-normalised columns)) + R + 0.105 J, eval written as rank/(n+1)
- environment: box/final/requirements-lock.txt (python 3.12.15 + pinned pip freeze); env.txt in this zip
- offset: ${OFF:-none} (OFF=<va.npy>:<ev.npy>:<g>, a fixed probit-scale offset g*col on the combo side; set the same OFF for box2_combo.py and box2_combo_va.py)
- recipe: $([ -n "${BAG:-}" ] && echo "L33 bag over ${BAG} event halves (BAG=${BAG} for box2_combo_va.py; box2_combo.py PICK=bag)" || echo "single Caruana-48 refit (PICK=refit)")
- honest nested + CSV: \`OMP_NUM_THREADS=1 .venv/bin/python box/box2_combo.py --kept-combo $KEPT --out $CSV --nb 16 --jobs 60\`
  (the CSV uses the recipe its HONEST lines picked: refit or L33 bag over 16 halves; meta.json holds the full-val REFIT weights)
- val side + eval rebuild check: \`.venv/bin/python box/box2_combo_va.py OUT $TAG=$KEPT:$CSV\` (export.log)
- family files: md5.tsv (paths are box2-local; the files are on box-results under their own names)
EOF
(cd $W && ../../Huawei-TechArena-2026/.venv/bin/python -m zipfile -c ../box2_${TAG}_repro.zip *)
echo "ZIP_OK ../fm2/box2_${TAG}_repro.zip"; grep -v "^pool" $W/export.log | head -3
