#!/usr/bin/env bash
# venue/make_tarball.sh [OUT.tgz]: slim code tarball for Plan B (scp to the VM when git clone is not possible).
# Contents: venue/ toolkit/ phase2/ rehearsal/ requirements*.txt make_synth.py AGENTS.md + VERSION (commit), from the
# COMMITTED tree (git archive), so no data, caches, logs or submissions get in. The wheelhouse travels separately.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$REPO/../tk_venue.tgz}"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
STAGE="$(mktemp -d "${VENUE_WORK:-$HOME/venue_work}/tarball.XXXXXX" 2>/dev/null || mktemp -d "$HOME/.tarball.XXXXXX")"
PATHS="venue toolkit phase2 rehearsal requirements.txt make_synth.py AGENTS.md"
mkdir -p "$STAGE/tk"
if git -C "$REPO" rev-parse HEAD >/dev/null 2>&1; then
  [ -z "$(git -C "$REPO" status --porcelain -- $PATHS)" ] || echo "!! uncommitted changes under $PATHS are NOT in the tarball (commit first)"
  git -C "$REPO" archive HEAD $PATHS | tar -x -C "$STAGE/tk"
  echo "$(git -C "$REPO" rev-parse --short HEAD) $(git -C "$REPO" rev-parse --abbrev-ref HEAD) $(date -u +%Y-%m-%dT%H:%MZ)" > "$STAGE/tk/VERSION"
else   # building from an unpacked tarball: copy, skipping anything that is not code
  (cd "$REPO" && tar -c --exclude='.cache' --exclude='__pycache__' --exclude='*.parquet' --exclude='*.csv' \
     --exclude='*.pkl' --exclude='*.log' --exclude='runs' $PATHS VERSION 2>/dev/null) | tar -x -C "$STAGE/tk"
fi
rm -rf "$STAGE/tk/toolkit/gpu_smoke/runs"
tar -czf "$OUT" -C "$STAGE" tk
rm -rf "$STAGE"
echo "tarball $OUT  $(du -h "$OUT" | cut -f1)  md5 $(md5sum "$OUT" | cut -d' ' -f1)  version $(tar -xzOf "$OUT" tk/VERSION 2>/dev/null)"
echo "on the VM:  tar -xzf $(basename "$OUT") && cd tk && bash venue/bootstrap.sh"
