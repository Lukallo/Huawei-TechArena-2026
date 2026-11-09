#!/usr/bin/env bash
# box/mkdata.sh NAME [SRC=data]: make data_NAME/ with symlinks to everything in SRC except final_* caches and
# cols.txt, so a final run (whose cache is always named final_*) gets its own folder but reuses the ft/sphfit/svd
# files already built in SRC. Run after the prep for that K is done in SRC.
set -e
cd "$(git rev-parse --show-toplevel)"
N=$1; S=${2:-data}; D=data_$N
mkdir -p "$D"
for f in "$S"/*; do
  b=$(basename "$f")
  case "$b" in final_*|cols.txt|box|l1) continue;; esac
  [ -e "$D/$b" ] || ln -s "$(realpath "$f")" "$D/$b"
done
echo "$D ready ($(ls "$D" | wc -l) links)"
