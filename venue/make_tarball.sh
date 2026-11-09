#!/usr/bin/env bash
# venue/make_tarball.sh [--ref TAG_OR_COMMIT] [OUT.tgz]   (LAPTOP ONLY: needs the git checkout)
# The code bundle for the VM (readiness A6: no git and no token ever on the VM; code travels by scp + md5).
#   git archive of REF (default HEAD; use the release tag, e.g. --ref venue-v1) restricted to
#   venue/ toolkit/ phase2/ (minus phase2/data/) rehearsal/ requirements*.txt make_synth.py AGENTS.md, plus
#   tk/VERSION (commit, ref, date) and tk/MANIFEST.md5 (md5 of every file; check on the VM with md5sum -c).
# Writes OUT.tgz (default ../tk_venue_<commit>.tgz) and OUT.tgz.md5. Committed files only: no data, caches or logs.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
REF=HEAD
OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="$2"; shift 2;;
    *) OUT="$1"; shift;;
  esac
done
git -C "$REPO" rev-parse --verify -q "$REF^{commit}" >/dev/null || { echo "not a commit: $REF (this script runs on the laptop, in the git checkout)"; exit 1; }
SHORT="$(git -C "$REPO" rev-parse --short "$REF^{commit}")"
TAG="$(git -C "$REPO" describe --tags --exact-match "$REF^{commit}" 2>/dev/null || true)"
OUT="${OUT:-$REPO/../tk_venue_$SHORT.tgz}"
mkdir -p "$(dirname "$OUT")"
OUT="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
PATHS="venue toolkit phase2 rehearsal requirements.txt make_synth.py AGENTS.md"
STAGE="$(mktemp -d "${VENUE_WORK:-$HOME/venue_work}/tarball.XXXXXX" 2>/dev/null || mktemp -d "$HOME/.tarball.XXXXXX")"
mkdir -p "$STAGE/tk"
if [ -z "$TAG" ]; then echo "!! $REF ($SHORT) carries no tag: fine for tests; for the venue use --ref <release tag>"; fi
if [ "$REF" = HEAD ] && [ -n "$(git -C "$REPO" status --porcelain -- $PATHS)" ]; then
  echo "!! uncommitted changes under $PATHS are NOT in the bundle (it is built from the commit)"
fi
# phase2/data/ (public-dataset adapters + fixtures) is offline-only: data files never go to the venue VM
git -C "$REPO" archive "$REF" $PATHS ":(exclude)phase2/data" | tar -x -C "$STAGE/tk" || { echo "git archive failed"; rm -rf "$STAGE"; exit 1; }
rm -rf "$STAGE/tk/toolkit/gpu_smoke/runs"
echo "$SHORT ${TAG:-untagged} $(date -u +%Y-%m-%dT%H:%MZ)" > "$STAGE/tk/VERSION"
(cd "$STAGE/tk" && find . -type f ! -name MANIFEST.md5 -printf '%P\n' | LC_ALL=C sort | xargs -d '\n' md5sum > MANIFEST.md5)
tar -czf "$OUT" -C "$STAGE" tk
NF=$(wc -l < "$STAGE/tk/MANIFEST.md5")
rm -rf "$STAGE"
M="$(md5sum "$OUT" | cut -d' ' -f1)"
echo "$M  $(basename "$OUT")" > "$OUT.md5"
echo "bundle $OUT  $(du -h "$OUT" | cut -f1)  $NF files  md5 $M  version: $SHORT ${TAG:-untagged}"
echo "VM:  md5sum $(basename "$OUT")   # must print $M"
echo "     tar -xzf $(basename "$OUT") && cd tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION && bash venue/bootstrap.sh"
