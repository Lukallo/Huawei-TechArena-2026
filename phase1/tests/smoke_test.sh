#!/usr/bin/env bash
# End-to-end smoke test on a small synthetic dataset, so changes can be checked without the private data:
#   make_synth -> convert -> pipeline val + final (production flags, backbone, bag, BAG_CFGS, BEST_ITER)
#   -> slatenet val + final (if torch is installed) -> blend val + final -> verify_sub -> AUC vs ground truth.
#
#   bash tests/smoke_test.sh [workdir]      # USERS=1500 ITEMS=1000 by default, about 5 minutes on 4 cores
#
# The synthetic data comes from the reverse-engineered generator: it catches crashes and misaligned rows,
# it says nothing about whether a modelling change helps on the real data.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
W=${1:-$(mktemp -d)}
mkdir -p "$W"
cd "$W"
export DATA_DIR="$W/data"
FLAGS=(PSKIP=1 BACKBONE=1 BB_COL=postU_pclick UCU=1 JOINT=1 POST_FIT=1 POST_ITEM=1 POST=1 RATES=1 NOCAL=1
       OE=1 KAPPA=1 K_SVD=14 SPH=1 MF=1 FT=1 EV=1)
step() { echo; echo "=== $*"; }

step "synthetic data"
python "$REPO/../make_synth.py" --out csv --users "${USERS:-1500}" --items "${ITEMS:-1000}"
step "convert"
python "$REPO/convert.py" --train csv/train.csv --evaluation csv/evaluation.csv --out "$DATA_DIR"

echo '{"num_leaves": 7, "min_data_in_leaf": 500, "learning_rate": 0.05, "n": 100}' > extra_bag.json
step "pipeline val (backbone + bag + BAG_CFGS)"
env "${FLAGS[@]}" BAG=1 BAG_CFGS=extra_bag.json NSEED=1 CACHE_X=1 python "$REPO/pipeline.py" val 2>&1 \
  | grep -v "epoch" | tee val.log
grep -q "backbone: init_score" val.log && grep -q "VAL bag AUC" val.log && grep -q "1 extra bag config" val.log

step "pipeline final, single model (BEST_ITER from val)"
env "${FLAGS[@]}" python "$REPO/pipeline.py" final 2>&1 | grep -v "epoch" | tee final_single.log
grep -q "rounds from best_iter.txt" final_single.log
mv submission.csv submission_single.csv
python "$REPO/verify_sub.py" submission_single.csv --evaluation csv/evaluation.csv

step "pipeline final, bag (production path)"
env "${FLAGS[@]}" BAG=1 BAG_CFGS=extra_bag.json NSEED=1 CACHE_X=1 python "$REPO/pipeline.py" final 2>&1 \
  | grep -v "epoch"
python "$REPO/verify_sub.py" submission.csv --evaluation csv/evaluation.csv --ref submission_single.csv
SUBS=(submission_single.csv submission.csv)

if python -c "import torch" 2>/dev/null; then
  step "slatenet val + final (2 seeds)"
  for s in 0 1; do
    EPOCHS=1 SEED=$s python "$REPO/slatenet.py" val 2>&1 | grep -v Warning | tail -4
    EPOCHS=1 SEED=$s python "$REPO/slatenet.py" final 2>&1 | tail -1
  done
  step "blend val + final (lag-dependent SlateNet weight)"
  cat > recipe.json <<'EOF'
{"name": "smoke", "out": "submission_blend.csv", "val_prefix": "",
 "components": [
   {"name": "lgb_bag", "final": "submission.csv", "val": "$DATA_DIR/{pre}pva_bag.npy", "weight": 0.8},
   {"name": "slatenet", "final": "$DATA_DIR/nn_ev_seed*.npy", "val": "$DATA_DIR/{pre}nn_va_seed*.npy", "weight": 0.2,
    "lag": {"hours": [0, 48], "weight": [0.15, 0.35]}}]}
EOF
  python "$REPO/blend.py" val recipe.json
  python "$REPO/blend.py" final recipe.json
  test -s submission_blend.csv.manifest.json
  python "$REPO/verify_sub.py" submission_blend.csv --evaluation csv/evaluation.csv --ref submission.csv
  SUBS+=(submission_blend.csv)
else
  echo "torch not installed: skipping slatenet.py and blend.py"
fi

step "AUC against the synthetic ground truth"
python - "${SUBS[@]}" <<'EOF'
import csv, sys
from sklearn.metrics import roc_auc_score
lab = {r["rowid"]: (int(r["clicked"]), float(r["p_true"])) for r in csv.DictReader(open("csv/eval_labels.csv"))}
ids = list(lab)
y = [lab[r][0] for r in ids]
print(f"  {'Bayes-optimal (true probabilities)':36s} {roc_auc_score(y, [lab[r][1] for r in ids]):.4f}")
for path in sys.argv[1:]:
    p = {r["rowid"]: float(r["predicted_probability"]) for r in csv.DictReader(open(path))}
    auc = roc_auc_score(y, [p[r] for r in ids])
    print(f"  {path:36s} {auc:.4f}")
    assert auc > 0.65, f"{path}: AUC {auc:.4f} is too close to random; rows are probably misaligned"
EOF
echo
echo "smoke test passed ($W)"
