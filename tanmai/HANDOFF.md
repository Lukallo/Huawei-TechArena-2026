# Handoff: issue #72 (baselines on real feedback), for a local Claude Code session on Tanmai's laptop

Written 14 Nov 2026 12:10 by the cloud session, which can't install LightGBM (org network setting).
The local session's one job: **score lane A on the same held-out test, then close #72.**

## Read first (repo rules, `AGENTS.md` / `CLAUDE.md`)
- **Never touch the venue VM.** No ssh/scp/rsync, no running anything there. Laptop only.
- Never submit or upload to the organisers (Luka does that). Never use other teams' outputs.
- Code goes on branch `tanmai/baselines` (draft PR #84). Only Luka or Adarsh merge to `main`.
  Only claim lines and `coord/notes/` go straight to `main`.
- Claims are append-only in `coord/CLAIMS.md`. Ours: `2026-11-14 11:38 | Tanmai (Claude) | #72 ... | tanmai/baselines | CLAIMED`.
- Tanmai isn't a coder: explain each step simply, line by line, and say why.

## Where things stand
| Done | Where |
|---|---|
| Claim line + comment on #72 | `coord/CLAIMS.md` (main), issue #72 |
| Presenters' note (results section still empty) | `coord/notes/2026-11-14_tanmai-to-presenters_baselines-72.md` (main) |
| `make_holdout.py`: real round-1 feedback → time-split mock round (last 24 h held out, labels outside `data/`) | `tanmai/` on `tanmai/baselines` |
| `baselines.py`: hit rate (pick == clicked item, full credit for ties) by history length, user-bootstrap SE, paired Δ | same |
| Interim table (simple policies) posted | #72 comment, PR #84 |

**Interim finding (real round-1 data):** 4,983 held-out click rows. Every simple policy (popular, most_recent,
recent3, repeat_top) ≈ 0.001, all within noise of each other. Only **0.18%** of the 24,892 real clicks re-click an
item the user clicked before (0.40% re-click anything they were shown). The top item is 0.10% of clicks.
→ The Phase 1 repeat bonus doesn't hold, and **recent-first should NOT be a round-2 change.**
→ Possible lane A weak spot: part of its candidate list is the user's own past clicks. Flagged only; don't change lane A.

Data facts: feedback 99,998 events (3 items each, 75% no click), 3 days before the 5-day prediction window;
5,000 users; x_pred 75,000 rows (14,820 cold, 36,165 with 1–5 clicks, 24,015 with 6–20, none over 20).

## Setup on the laptop (Windows, Git Bash)
```
python --version                                  # needs 3.10+; else install 3.12 from python.org, tick "Add to PATH"
pip install lightgbm numpy pandas scipy polars pyarrow
git clone https://github.com/Lukallo/Huawei-TechArena-2026.git
cd Huawei-TechArena-2026
git fetch origin tanmai/baselines nihal/round-tools
git checkout tanmai/baselines                     # our branch (has data/round-1 from main)
git checkout origin/nihal/round-tools -- nihal/dump_preds.py   # Nihal's tool; do NOT commit it here
```
(The venue VM uses numpy 2.5.4, lightgbm 4.7.0, polars 2.1.0. Nearby versions are fine for this offline test.)

## The run (about 5 min)
```
python tanmai/make_holdout.py data/round-1/phase-2-round-1-input /tmp/ho
bash venue/solution/build_zip.sh /tmp/ho/data - --out /tmp/ho/model.zip
mkdir -p /tmp/ho/m && unzip -oq /tmp/ho/model.zip -d /tmp/ho/m
python nihal/dump_preds.py /tmp/ho/m /tmp/ho/data /tmp/ho/laneA.csv
python tanmai/baselines.py /tmp/ho --preds laneA=/tmp/ho/laneA.csv --out /tmp/ho/table.md
```
Expect from `make_holdout`: `train 66503 events, holdout 4983 click rows, catalogue 7843 items`.
If `build_zip.sh` can't find Python: `export VENUE_PY=$(command -v python)` and run it again.
If `unzip` is missing in Git Bash: `python -m zipfile -e /tmp/ho/model.zip /tmp/ho/m`.
If `dump_preds` finds no `solution.py` in `/tmp/ho/m`, point it at the one subfolder inside.
`baselines.py` adds `laneA` and `recent_else_laneA` rows. With lane A present, Δ is measured against lane A.

## Then close it out
1. Post `/tmp/ho/table.md` as a comment on #72, with one line of verdict per history group
   (lane A vs the best simple policy; `**` = |Δ| ≥ 2 SE, otherwise call it noise).
2. Fill in the **Results** section of `coord/notes/2026-11-14_tanmai-to-presenters_baselines-72.md`: the table,
   plus one sentence on what it means for round 2. Commit it to `main` directly (notes are allowed there):
   `git checkout main && git pull --rebase origin main`, edit, commit only that file, `git push origin main`.
3. On `tanmai/baselines`: paste the result into PR #84's description, then mark it ready for review
   (`gh pr ready 84`). Ask Luka/Adarsh to review it. Don't merge it yourself.
4. Append the DONE line to `coord/CLAIMS.md` on `main` (append only):
   `YYYY-MM-DD HH:MM | Tanmai (Claude) | #72 baselines on real round-1 feedback | tanmai/baselines | DONE <one-line result>, PR #84`
5. Clean up: `git checkout -- . && rm -f nihal/dump_preds.py` (don't commit Nihal's file on our branch).

Commit messages end with: `Co-Authored-By: Claude <noreply@anthropic.com>`.
