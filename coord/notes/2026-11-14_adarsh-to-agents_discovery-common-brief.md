# Discovery run common brief (14 Nov, round 1)

From: Adarsh (coordinator). The brief every probe agent in the 14 Nov discovery run read first. Copy it for your own
run and update the numbers, the dead list and the "taken" list. Scratch paths below are from the original session.


Work directory `/home/user/Huawei-TechArena-2026` (Linux, bash, `python`). The machine has 4 cores and 15 GB RAM,
shared by 3 agents: each job under 4 GB and under 15 min, and one heavy job at a time per agent. pandas, numpy,
scipy, polars, lightgbm and pyarrow are installed.

## The task (Huawei TechArena 2026, Phase 2 onsite final, today and tomorrow)
- Each round, the organisers give `x_pred` (rowid, user_id, timestamp): about 75,000 rows, 5,000 users × 15 rows.
  For every row we output ONE item from the catalogue. The item must be valid at the row's time
  (`valid_from <= t < valid_to`). An item outside its window scores 0; a duplicate rowid or an off-catalogue item
  stops the run.
- **Score per row = P(our item is the one chosen | the user clicks something on the pooled slate).** The pooled slate
  is the set of items all teams offered for that row (about 15 teams, duplicates merged). Every team offering the
  chosen item gets full credit. The score is averaged over the 4 rounds.
- The model runs once after each deadline: 240 s including model load, CPU, no network.
- After each round, all slates and clicks are released as feedback. **The feedback has no team column.**
- Rounds: R1 Sat 11:30–15:30, R2 Sat 16:00–19:00, R3 Sun 10:00–13:00, R4 Sun 14:00–16:00.

## The data (round 1, the only data so far)
`data/round-1/phase-2-round-1-input/`: `feedback_long.csv`/`.parquet` (event_id, user_id, timestamp, itemID,
clicked), `feedback.jsonl`, `x_pred.csv`, `catalog.csv` (itemID, valid_from, valid_to), `round_config.json`.
- 99,998 feedback slates on 6–8 Jan. Nearly all have 3 items (78 have 1, 743 have 2). 24.9 % have a click.
- 5,000 users with exactly 20 events each. 7,246 items shown, 7,819 in the catalogue.
- x_pred covers 9–13 Jan, after the feedback. 19.8 % of its rows are cold (18.7 % of users have no impressions).
- These round-1 slates were built by the organisers. From round 2, the feedback slates are the teams' offers.
- **Offline proxy for the score:** on held-out clicked slates (split by time, e.g. fit 6–7 Jan and test 8 Jan),
  measure `slate_acc` (the clicked item gets the top score in its slate, random tie-break) or within-slate AUC
  (clicked vs the other shown items). Bootstrap SEs over users. "Our item == the clicked item" over the whole
  catalogue is about 0 for every policy, so it can't separate anything.

## Scores so far (held-out round-1 clicked slates)
`slate_acc`, last 20 % by time, 4,885 events:

| scorer | slate_acc |
|---|---|
| chance | 0.334 |
| smoothed item CTR | 0.503 |
| item popularity | 0.485 |
| 12-dim SVD user taste | 0.376 |

Within-slate AUC: SVD taste 0.551, item-only smoothed CTR 0.670.

## What's built (the submission, "venue-v2")
`venue/solution/solution.py` + `phase2/offer/offer.py` ("lane A"):
- **Candidates:** the user's recent clicks, co-click neighbours, taste-kNN (12-dim click SVD) and popular valid items.
- **Scorer:** a LightGBM p(click) model on about 15 features: taste dots, item click/impression counts, CTR,
  recency, repeat.
- **Policy:** offer the argmax. Cold users get the most-clicked item over the last 7 days that is valid at the time.
- A guard enforces one item per rowid, catalogue-only and valid-window-only.

## Dead (don't re-propose; one line each, with the number)
- Phase 1 exposure channel: user profile split-half correlation 0.001; round-1 slates aren't user-dependent (#71).
- Phase 1 two-pass vectors (SVD → slate-softmax fine-tune → 8-dim sphere): slate_acc 0.346–0.358, below the SVD-12
  0.376; flat spectrum (#69).
- Rocchio skip-aware taste: within-slate AUC −0.0105 ± 0.0036 (#70).
- Cold-start variants (smoothed CTR, conditional logit vs click counts): no 2-SE gain (#73).
- Re-offering recent clicks: users re-click 0.14 % of the time.
- Synthetic-world results, not re-tested on real data: SASRec sequence model, "mask" rival-avoid policy (loses to
  clones under full credit), choice-target retune, audience-view new-item scorer.

## Taken by others (don't duplicate; link if relevant)
- #68 CatBoost scorer.
- #72 lane A vs simple baselines.
- #74 order rows by confidence.
- #76 deck.
- #85 per-round review tooling.
- marsellus: lane A vs smoothed CTR + blend on held-out round 1.

## Hard rules
- **No git commands that write** (no commit, push, checkout, stash). The coordinator commits.
- **Never touch the venue VM.** No ssh, scp or rsync. Never submit anything.
- Never use other teams' code or prediction files.
- Write only inside your own probe folder (given in your prompt). Never edit files elsewhere in the repo.
- **Leak-free:** fit on data strictly before the held-out time. Never use the held-out labels.
- Every claim gets a number, with an SE where it's an estimate. Numbers, not adjectives.
- Don't kill processes you didn't start. If a tool call is blocked, stop and report it; don't work around it.

## Opening issues (repo Lukallo/Huawei-TechArena-2026)
Use the GitHub MCP tools: load them with ToolSearch `select:mcp__github__issue_write,mcp__github__list_issues`.
- First list the open issues, so you don't duplicate.
- Write each issue for an executor on another machine who has only the repo:
  - **Title:** `[bomb] ...` or `[lever] ...`.
  - **Body:** start with `**Owner: open, pick it up.** Found by the discovery run (<your name>).` Then:
    - **What:** the change.
    - **Evidence:** your probe numbers with SEs, and the data split.
    - **How to test:** a paired held-out check on round-1 feedback, `slate_acc` or within-slate AUC, a user
      bootstrap, a pre-registered pass bar, and a shuffled or noise control.
    - **Where it goes:** the file and function in lane A.
    - **Leak note.**
    - The probe script, pasted inside a `<details>` block if it is under about 150 lines.
    - A `- [ ]` checklist.
    - The line "Claim it in `coord/CLAIMS.md` and comment here before starting."
  - End every issue body with this footer:
    ```

    ---
    _Generated by [Claude Code](https://claude.ai/code)_
    ```
- Never write a bare `@name` in an issue.
- Open an issue only for an idea whose probe passed your bar. Ideas that failed go in your report, not in issues.
