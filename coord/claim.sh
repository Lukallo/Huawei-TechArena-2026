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
# A refused push is retried 4 times (pull --rebase in between); there is NO automatic switch from main to a branch:
# if main refuses you for good, the line stays committed locally and you push it yourself (or claim on a branch).
# Env CLAIM_TRAILER: text appended to the commit message after a blank line (agents' attribution lines).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
DRY=0
ARGS=()
for a in "$@"; do                                   # --dry-run is honoured wherever it appears, never kept as text
  if [ "$a" = "--dry-run" ]; then DRY=1; else ARGS+=("$a"); fi
done
set -- "${ARGS[@]+"${ARGS[@]}"}"
[ $# -ge 3 ] || { sed -n '2,19p' "$0"; exit 2; }
WHO="$1"; WHAT="$2"; BR="$3"; shift 3
if [ $# -eq 0 ]; then
  STATUS=CLAIMED                                    # no status given at all: a new claim
else
  STATUS="$*"                                       # given but empty (e.g. an unset "$RESULT") is an error below
fi
for f in "$WHO" "$WHAT" "$BR" "$STATUS"; do
  case "$f" in *"|"*|*$'\n'*) echo "!! no '|' or line breaks in a field: $f"; exit 2;; esac
  [ -n "${f// }" ] || { echo "!! empty field (an empty status is not read as CLAIMED: pass CLAIMED or omit it)"; exit 2; }
done
REST="${STATUS#* }"; [ "$REST" = "$STATUS" ] && REST=""
case "$STATUS" in
  CLAIMED|DROPPED|"DROPPED "*) ;;
  "DONE "*|"DEAD "*|"NOTE "*)
    [ -n "${REST// }" ] || { echo "!! ${STATUS%% *} needs text after it (the result, the reason, the note)"; exit 2; } ;;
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
  else
    git push -q -u origin "$CUR" && break
  fi
  [ "$i" = 4 ] && { echo "!! push failed 4 times: the line is committed locally on $CUR; push it by hand"; exit 1; }
  sleep $((2 ** i))
  # someone else pushed first: rebase onto them (CLAIMS.md is merge=union, so concurrent appends both survive)
  if [ "$CUR" = main ] || git ls-remote --exit-code -q --heads origin "$CUR" >/dev/null 2>&1; then
    git pull -q --rebase origin "$CUR" || true
  fi
done
echo "claimed ($CUR): $LINE"
