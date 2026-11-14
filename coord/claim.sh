#!/usr/bin/env bash
# coord/claim.sh: append ONE line to coord/CLAIMS.md with the time read from the clock (UTC), commit only that file,
# push. The only way to write a claims line (AGENTS.md §2): nobody types a timestamp by hand.
#
#   coord/claim.sh [--dry-run] "<who>" "<what, one sentence>" <branch|-> [STATUS ...]
#
#   who     your name, plus the agent in brackets: "Mithil Mudholkar (claude)"
#   branch  the branch the work lives on, or - for none
#   STATUS  CLAIMED (default) | DONE <result, number, file> | DEAD <why> | DROPPED [why] | NOTE <text>
#
# Examples
#   coord/claim.sh "Adarsh (claude)" "#90 re-offer own past click" adarsh/reoffer CLAIMED
#   coord/claim.sh "Adarsh (claude)" "#90 re-offer own past click" adarsh/reoffer "DONE +0.004 +- 0.002, PR #97"
# QUOTE the status when it contains '#': unquoted, the shell drops everything from ' #' on.
# Push: on main, pull --rebase then push main (retries if someone pushed first). On any other branch: commit there and
# push that branch; the claim is visible once the branch has a draft PR with [claim] in the title (AGENTS.md §2).
# Env CLAIM_TRAILER: text appended to the commit message after a blank line (agents' attribution lines).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DRY=0
[ "${1:-}" = "--dry-run" ] && { DRY=1; shift; }
[ $# -ge 3 ] || { sed -n '2,18p' "$0"; exit 2; }
WHO="$1"; WHAT="$2"; BR="$3"; shift 3
STATUS="${*:-CLAIMED}"
for f in "$WHO" "$WHAT" "$BR" "$STATUS"; do
  case "$f" in *"|"*|*$'\n'*) echo "!! no '|' or line breaks in a field: $f"; exit 2;; esac
  [ -n "${f// }" ] || { echo "!! empty field"; exit 2; }
done
case "$STATUS" in
  CLAIMED|DROPPED|"DROPPED "*|"DONE "?*|"DEAD "?*|"NOTE "?*) ;;
  *) echo "!! STATUS must be CLAIMED, DONE <result>, DEAD <why>, DROPPED [why] or NOTE <text>; got: $STATUS"; exit 2;;
esac
LINE="$(date -u +'%Y-%m-%d %H:%M') | $WHO | $WHAT | $BR | $STATUS"
F=coord/CLAIMS.md
if [ "$DRY" = 1 ]; then echo "would append: $LINE"; exit 0; fi
git diff --cached --quiet || { echo "!! other changes are staged: commit or unstage them first"; exit 2; }
CUR="$(git rev-parse --abbrev-ref HEAD)"
[ "$CUR" = main ] && git pull -q --rebase origin main
[ -z "$(tail -c1 "$F")" ] || echo >> "$F"          # the file must end with a newline before we append
echo "$LINE" >> "$F"
git add "$F"
MSG="claims: ${STATUS%% *} ${WHAT:0:60}"
[ -n "${CLAIM_TRAILER:-}" ] && MSG="$MSG"$'\n\n'"$CLAIM_TRAILER"    # e.g. an agent's attribution lines
git commit -q -m "$MSG" -- "$F"
for i in 1 2 3 4; do
  if [ "$CUR" = main ]; then
    git push -q origin main && break
    git pull -q --rebase origin main
  else
    git push -q -u origin "$CUR" && break
  fi
  sleep $((2 ** i))
  [ "$i" = 4 ] && { echo "!! push failed 4 times: the line is committed locally, push it by hand"; exit 1; }
done
echo "claimed ($CUR): $LINE"
