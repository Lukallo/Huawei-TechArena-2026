#!/usr/bin/env bash
# toolkit/lgb_cuda.sh [VENV_DIR]   CUDA LightGBM for TRAINING on the H100, in a side venv. A PERSON types this on the
# VM (AGENTS.md §7: no agent on the venue VM).
#
# Why: the image's lightgbm 4.7.0 is the PyPI wheel, which has no CUDA ("CUDA Tree Learner was not enabled";
# toolkit/gpu_smoke/RESULTS.md). The same version built from source with USE_CUDA=ON trained 2x faster on the H100
# with identical AUC (smoke test run 1: build 51 s).
# What it does:
#   1. finds nvcc (PATH, /usr/local/cuda*/bin). None -> exit 3: keep LightGBM on the CPU, or pair CatBoost with
#      XGBoost, which are both GPU in the image:  catboost_run.py DATA --libs cat,xgb
#   2. makes VENV_DIR (default ~/venvs/lgb-cuda) that sees every package of the scoring venv through a .pth file and
#      overrides ONLY lightgbm, built from source at the scoring venv's exact version (so its model files are the
#      format the scoring image reads)
#   3. verifies: a CUDA training run in the side venv, then the scoring venv's STOCK lightgbm loads that model and
#      gives the same predictions. Prints LGB_CUDA OK only if both hold.
# The scoring venv is never modified. Inference stays on the stock CPU lightgbm; only training uses the side venv:
#   ~/venvs/lgb-cuda/bin/python phase2/offer/catboost_run.py DATA_DIR --libs cat,lgb --require-gpu
# Env: BASE_PY (default /opt/techarena/venvs/torch/bin/python, else python3), CUDA_ARCH (default 90 = H100).
# Test mode (no GPU needed): LGB_CUDA_SELFTEST=1 builds with USE_CUDA=OFF and verifies on the CPU (checks steps 2-3).
set -euo pipefail
BASE_PY="${BASE_PY:-/opt/techarena/venvs/torch/bin/python}"
[ -x "$BASE_PY" ] || BASE_PY="$(command -v python3)"
DST="${1:-$HOME/venvs/lgb-cuda}"
ARCH="${CUDA_ARCH:-90}"
SELFTEST="${LGB_CUDA_SELFTEST:-0}"
VER="$("$BASE_PY" -c 'import lightgbm; print(lightgbm.__version__)')"
BASE_SITE="$("$BASE_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "== lgb_cuda: base $BASE_PY (lightgbm $VER) -> $DST"

if [ "$SELFTEST" = 1 ]; then
  USE_CUDA=OFF; DEV=cpu
  echo "   SELFTEST: USE_CUDA=OFF, verification on the CPU"
else
  NVCC="$(command -v nvcc || true)"
  for d in /usr/local/cuda/bin /usr/local/cuda-*/bin; do
    [ -z "$NVCC" ] && [ -x "$d/nvcc" ] && NVCC="$d/nvcc"
  done
  if [ -z "$NVCC" ]; then
    echo "!! no nvcc (CUDA compiler) on this machine: LightGBM cannot be built for the GPU here."
    echo "   Keep LightGBM on the CPU, or use the two GPU boosters the image already has:"
    echo "   python phase2/offer/catboost_run.py DATA_DIR --libs cat,xgb --require-gpu"
    exit 3
  fi
  export PATH="$(dirname "$NVCC"):$PATH" CUDACXX="$NVCC"
  nvidia-smi -L >/dev/null 2>&1 || { echo "!! nvidia-smi sees no GPU"; exit 3; }
  echo "   nvcc: $NVCC ($("$NVCC" --version | tail -1))"
  USE_CUDA=ON; DEV=cuda
fi

[ -x "$DST/bin/python" ] || "$BASE_PY" -m venv "$DST"
P="$DST/bin/python"
SITE="$("$P" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
# site.addsitedir (not a bare path line) so the scoring venv's own .pth files (editable installs etc.) are processed
# too; it appends after the side venv's own site-packages, so the side venv's lightgbm still wins
echo "import site; site.addsitedir('$BASE_SITE')" > "$SITE/_scoring_venv.pth"
# --target: pip installs into the side venv only and never touches (uninstalls) the scoring venv's lightgbm
T=$(date +%s)
"$P" -m pip install -q --no-deps --no-binary lightgbm --target "$SITE" --upgrade "lightgbm==$VER" \
  --config-settings=cmake.define.USE_CUDA="$USE_CUDA" --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES="$ARCH" \
  || { echo "!! LightGBM build FAILED: keep LightGBM on the CPU (or --libs cat,xgb)"; exit 4; }
echo "   built in $(( $(date +%s) - T ))s"

W="$(mktemp -d "${TMPDIR:-/tmp}/lgbcuda.XXXXXX")"
"$P" - "$W" "$DEV" <<'EOF' || { echo "!! training in the side venv FAILED"; exit 5; }
import sys, numpy as np, lightgbm as lgb
w, dev = sys.argv[1:3]
rng = np.random.default_rng(0)
X = rng.random((20000, 20)); y = (X[:, 0] + 0.3 * rng.standard_normal(20000) > 0.5).astype(float)
b = lgb.train(dict(objective="binary", device_type=dev, num_leaves=31, verbose=-1), lgb.Dataset(X, y), 50)
b.save_model(f"{w}/m.txt"); np.save(f"{w}/X.npy", X); np.save(f"{w}/p.npy", b.predict(X))
print(f"   side venv: lightgbm {lgb.__version__} from {lgb.__file__}, trained with device_type={dev}")
EOF
"$BASE_PY" - "$W" <<'EOF' || { echo "!! the scoring venv's lightgbm cannot read the model: do NOT use it"; exit 6; }
import sys, numpy as np, lightgbm as lgb
w = sys.argv[1]
d = np.abs(lgb.Booster(model_file=f"{w}/m.txt").predict(np.load(f"{w}/X.npy")) - np.load(f"{w}/p.npy")).max()
print(f"   scoring venv: stock lightgbm {lgb.__version__} loads it, max |prediction diff| {d:.2e}")
assert d < 1e-6
EOF
rm -rf "$W"
echo "LGB_CUDA OK: train with  $P phase2/offer/catboost_run.py DATA_DIR --libs cat,lgb --require-gpu"
