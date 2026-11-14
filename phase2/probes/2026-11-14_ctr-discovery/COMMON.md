# Discovery run 4 common brief: how item appeal (CTR) is represented (14 Nov, round 1)

From: Mithil's coordinator session (copied from Adarsh's run-1 brief, numbers, dead list and "taken" list updated at
13:51 UTC). Every probe agent in discovery run 3 reads this first.


Work directory `/home/user/Huawei-TechArena-2026` (Linux, bash, `python`). The machine has 4 cores and 15 GB RAM,
shared by 1 agent and the coordinator: each job under 4 GB and under 15 min, one heavy job at a time per agent, and **at most 2 threads
per job** (`export OMP_NUM_THREADS=2 N_THREADS=2`; LightGBM `num_threads=2`). pandas, numpy, scipy, polars,
pyarrow, lightgbm, xgboost and catboost are installed (CPU only, no GPU here).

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

The shipped LightGBM scorer itself (lane A, `phase2/offer/catboost_run.py <data> --libs lgb --device cpu`, train the
first 80 % of events by time, test the last 20 %): within-slate AUC **0.6702 ± 0.0071**, top-1 on one-click test
slates 0.512 (2,831 slates). Leak control (training clicks scrambled within slates, histories rebuilt): 0.4965.
Its top features by gain: item_ctr, item_clk_share, item_imp_share, then the taste-affinity group. `--sanity` runs
the controls.

## What's built (the submission, "venue-v2")
`venue/solution/solution.py` + `phase2/offer/offer.py` ("lane A"):
- **Candidates:** the user's recent clicks, co-click neighbours, taste-kNN (12-dim click SVD) and popular valid items.
- **Scorer (your scope):** a LightGBM p(click) model on about 15 features: taste dots, item click/impression counts,
  CTR, recency, repeat. Built in `phase2/offer/offer.py` (`OfferModel.fit`, `_features`, `_windows`) with
  `toolkit/gbdt.py`. Training rows are every shown item of every labelled slate in the fit window, clicked = 1,
  shown-not-clicked = 0; binary logloss; early stopping on the last part of the window. Read this code: it is what
  you are trying to beat.
- **Policy:** offer the argmax. Cold users get the most-clicked item over the last 7 days that is valid at the time.
- A guard enforces one item per rowid, catalogue-only and valid-window-only.

## Dead (don't re-propose; one line each, with the number)
- Phase 1 exposure channel: user profile split-half correlation 0.001; round-1 slates aren't user-dependent (#71).
- Phase 1 two-pass vectors (SVD → slate-softmax fine-tune → 8-dim sphere): slate_acc 0.346–0.358, below the SVD-12
  0.376; flat spectrum (#69).
- Rocchio skip-aware taste: within-slate AUC −0.0105 ± 0.0036 (#70).
- Cold-start variants (smoothed CTR, conditional logit vs click counts): no 2-SE gain (#73).
- Re-offering recent clicks: users re-click 0.14 % of the time.
- The calendar (discovery run 2): no horizon decay and no new-item effect between the 6-8 Jan feedback and the 9-13 Jan
  window; click propensity falls with the user's event index (0.553 -> 0.124), not with clock time or item age (#91).
- **Booster choice (#68, closed):** on these round-1 splits CatBoost, XGBoost and blends all lose to the shipped
  LightGBM (within-slate AUC paired vs 0.6702: CatBoost −0.0119 ± 0.0040, tuned CatBoost (20 configs) −0.0158 ± 0.0038,
  XGBoost −0.0045 ± 0.0032, equal blend −0.0066 ± 0.0027). Don't propose another library or hyperparameter search.
- Synthetic-world results, not re-tested on real data: SASRec sequence model, "mask" rival-avoid policy (loses to
  clones under full credit), choice-target retune, audience-view new-item scorer.

- **Discovery run 3 (GBDT scorer):** on these splits the shipped LightGBM is BELOW plain smoothed item CTR (prior 20):
  slate_acc −0.0127 ± 0.0059 (80/20), −0.0159 ± 0.0046 (6-7 → 8 Jan). Dead there: choice-model item appeal
  a_i from P(i | slate) with user/event-index effects (vs CTR −0.004 / +0.004, = permuted control); a non-parametric
  (empirical-Bayes histogram) prior instead of linear shrinkage (+0.001 ± 0.003); penalising items the user was shown
  and skipped (58 rows); training the GBDT on clicked slates only; whole-window item counts for training rows.
- Two-tower net (in-slate softmax, user = mean clicked-item embedding): = item bias; taste part 0.50 (dead).
- Blends of LightGBM and CTR, one global weight or gated per row (user-history bins, item-impression bins, per-row
  uncertainty / inverse variance): all ≈ plain CTR (best +0.002 ± 0.003); the learned weight puts 75-99 % on CTR.
- Data facts: no position effect (clicks 8,230 / 8,427 / 8,102 by display slot); display order = catalogue row order;
  every catalogue validity window starts on or after 9 Jan (no validity signal inside the feedback); median item has
  ~31 training impressions and ~3 clicks; day-to-day item CTR correlation 0.29-0.44; over-dispersion of item CTR
  z-variance 2.38 (appeal is real, but noisy per item).

## Taken by others (don't duplicate; link if relevant)
- **CTR variants already built or claimed:** #89 / PR #97 time-decayed CTR (tau 48 h, merged); #91 / #105 weighting
  CTR or popularity by the clicking user's event index; #86 `appeal_alpha` (blend of item appeal into lane A, off by
  default, decided on round-1 labels by `phase2/appeal/decide_r2.py`); #100 capped appeal blend (dead).
- #109 refit lane A GBDT on all rows (passes, being wired).
- #95 (Nihal): a within-slate choice model, LightGBM lambdarank grouped by event, as-of item/user features. **Changing
  the training objective to a ranking/choice loss is taken.**
- #89 time-decayed item CTR (tau 48 h). #91 / #105 weighting CTR or popularity by the user's event index.
- #90 re-offer the user's own past click. #94 cap k_model. #100 capped appeal blend. #93 prepare.py shape check.
- #72 lane A vs simple baselines.
- #74 order rows by confidence.
- #76 deck.
- #85 per-round review tooling.
- marsellus: lane A vs smoothed CTR + blend on held-out round 1.

## Hard rules
- **Don't open GitHub issues yourself in this run.** Put each passing idea in your report with everything an issue
  needs (below); the coordinator checks it and opens it.
- **No git commands that write** (no commit, push, checkout, stash). The coordinator commits.
- **Never touch the venue VM.** No ssh, scp or rsync. Never submit anything.
- Never use other teams' code or prediction files.
- Write only inside your own probe folder (given in your prompt). Never edit files elsewhere in the repo.
- **Leak-free:** fit on data strictly before the held-out time. Never use the held-out labels.
- Every claim gets a number, with an SE where it's an estimate. Numbers, not adjectives.
- Don't kill processes you didn't start. If a tool call is blocked, stop and report it; don't work around it.

## What a passing idea needs (the coordinator turns it into an issue; repo Lukallo/Huawei-TechArena-2026)
- Write each idea for an executor on another machine who has only the repo:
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
