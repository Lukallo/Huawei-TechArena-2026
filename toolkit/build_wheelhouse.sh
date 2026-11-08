#!/usr/bin/env bash
# Build an offline wheelhouse for the venue VM (Python 3.12, manylinux x86_64), in case it has no internet.
# Run on a laptop or box (NOT the venue VM): bash toolkit/build_wheelhouse.sh REQUIREMENTS_FILE OUT_DIR
# Install on the VM, typed by a human: pip install --no-index --find-links OUT_DIR -r REQUIREMENTS_FILE
set -uo pipefail
REQ=${1:?requirements file (ops drafts/huawei-phase2-requirements.txt)}; OUT=${2:-wheelhouse}
mkdir -p "$OUT"; LOG="$OUT/build.log"; : > "$LOG"
PIPDL=(pip download --timeout 30 --retries 8 --dest "$OUT" --only-binary=:all: --python-version 3.12 --implementation cp --abi cp312
       --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux_2_28_x86_64 --platform any)
fail=()
# one package at a time, so one unavailable package doesn't block the rest
grep -vE '^\s*(#|$)' "$REQ" | sed 's/#.*//; s/[[:space:]]*$//' | while read -r pkg; do
  if "${PIPDL[@]}" "$pkg" >>"$LOG" 2>&1; then echo "OK   $pkg"; else echo "FAIL $pkg"; fi
done | tee "$OUT/status.txt"
# fallbacks for names that have no cp312 wheel under that name (faiss-gpu on PyPI stops at py3.10)
if grep -q '^FAIL faiss-gpu' "$OUT/status.txt"; then
  for alt in faiss-gpu-cu12 faiss-cpu; do
    "${PIPDL[@]}" "$alt" >>"$LOG" 2>&1 && echo "OK   $alt (fallback for faiss-gpu)" | tee -a "$OUT/status.txt"
  done
fi
( cd "$OUT" && md5sum *.whl > MD5SUMS ) ; du -sh "$OUT"; ls "$OUT"/*.whl | wc -l
