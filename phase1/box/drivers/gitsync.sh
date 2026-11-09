#!/usr/bin/env bash
# Pull --rebase --autostash and push claude-dev; on conflicts in append-only files (RESULTS.md, MESSAGES.md,
# gate_log.tsv, QUEUE.md hunks) keep both sides (ours then theirs) and continue. Usage: bash box/drivers/gitsync.sh
cd "$(dirname "$0")/../.."
git pull -q --rebase --autostash origin claude-dev 2>/dev/null
while [ -d .git/rebase-merge ] || [ -d .git/rebase-apply ]; do
  for f in $(git diff --name-only --diff-filter=U); do
    python3 - "$f" <<'PY'
import re, sys
p = sys.argv[1]; s = open(p).read()
s = re.sub(r'<<<<<<< [^\n]*\n(.*?)=======\n(.*?)>>>>>>> [^\n]*\n', lambda m: m.group(1) + m.group(2), s, flags=re.S)
open(p, 'w').write(s)
PY
    git add "$f"
  done
  GIT_EDITOR=true git rebase --continue >/dev/null 2>&1 || break
done
git push -q origin claude-dev && echo pushed
