# Fable round 3: paste everything below the line into a new Claude Code window running Fable

---

You're the outside expert for team **Learn2RecSmartly** in Huawei TechArena 2026, Phase 1: click prediction on synthetic
recommendation data, ranked by **global ROC AUC on a private split**. **The deadline is 23:59 UTC tonight (4 Nov).** The repo
is this folder. It's Git Bash on Windows and the username has a space, so quote paths. Python:
`$HOME/.venvs/techarena/Scripts/python.exe`.

## Where we are
- Public **#15 at 0.832783**, effectively tied with #16. The top teams are at 0.8335–0.8347. We want about **+0.0003 or more** of
  real held-out gain to be safe.
- Earlier Fable rounds:
  - **Round 1** gave our biggest jump (+0.00145): rebuilding a *decorrelated* public pipeline (Russ-YANG WALS + LightGBM) as
    a second lineage.
  - **Round 2** (`docs/R5_LOOP/FABLE_ROUND2.md`, read it first) ran 24 tests. It found one small real rider (item-group ×
    time-bucket lift, +0.00008) and concluded: **"the gap to the top teams is how well taste is estimated, not a missed
    feature."**

## Your mission: a better taste estimate, built as a new lineage
Round 2 suggests the leaders estimate each user's and item's taste more accurately than we do. Our in-house twin
experiments agree. With the *true* user tastes known, item vectors gain about +0.004 AUC. Our realistic estimators only
reached a fraction of that.

Work out **how to estimate taste better and turn that into a decorrelated scoring lineage**, because decorrelated
lineages are what has paid off here. Some directions, but form your own view first:
- joint EM / variational fits of taste, exposure and no-click propensity;
- full posterior-predictive scoring (integrating over uncertainty, especially for thin-history users);
- different factorisation objectives (the 11-way choice likelihood with the outside option, skips as weighted
  negatives);
- warm-up clicks as extra evidence;
- whatever the generator really looks like when you study the data.

Earlier attempts are listed in the dead list; don't repeat them blindly. If you think one was done wrong, say why and
redo it properly.

## How to work (this is what has worked here)
1. **Fresh eyes first.** Study `INSTRUCTIONS.md`, `data/train.npz` and `data/eval.npz` (see `convert.py`) and form your own
   hypotheses before reading our notes in depth.
2. **Then the dead list.** `git fetch -q origin`, then `git show origin/main:docs/LOOP_CLAIMS.md` (about 200 lines, every
   loop's tests). Use it to learn what was tried, not how to think.
3. **Iterate:** hypothesis → cheap test → number → next hypothesis. **Don't stop early** and don't conclude it's
   unreachable. Keep going until you have a lead that clearly moves us.
4. **The gate** (use exactly this; it has carried over 1:1 to the board):
   - **Base:** the current best val blend, `box2_PROBE_P5_va.npy` (val 0.81935). Its rows are in the pool `va_rowidx`
     order: `y_va` and `va_rowidx` are in `pool_r6_rg.npz`, and event ids are `data/train.npz["r_ev"][va_rowidx]`. Both files
     are in `C:\Users\ADARSH~1\AppData\Local\Temp\claude\C--Users-Adarsh-Arun-Downloads-Huawei-TechArena-2026\a6c77f79-2658-4c67-a075-9306edae804d\scratchpad\`
     (under `rel\` and `pool\`). Copy them somewhere of your own first.
   - **Riders** (a single column): `probit(rank(P5)) + w·z(col)`. **Choose w by grid search on training folds, never
     logistic regression**, which silently returns 0 for small-scale columns. Use 4 random event folds and **two fold
     seeds**, and report the mean and per-fold deltas.
   - **Families** (a full new score): rank-blend it with P5, choosing the blend weight by grid search the same way.
   - Validation split (VAL_DAY=4): each user's first event after the day-4 cutoff, with labels only from before it.
     Use labels and impressions strictly before each row's cutoff, plus the row's own slate. No leaks.
5. **Keep a running list** in `docs/R5_LOOP/FABLE_ROUND3.md`, updated after every test: hypothesis, test, exact number
   with folds, verdict. **Log small consistent gains too**, because they can still go into tonight's final blend.
6. **Compute:**
   - **This machine** (16 GB / 8 cores) is shared with another Claude window. Keep each process under about 4 GB, and run
     anything heavier through `. r6_ramgate.sh; run NAME LOG PEAK_GB cmd...`.
   - **Big jobs** go to a teammate's 400 GB server: write the spec under a `## BOX JOB:` heading in your file, and the
     coordinator window posts it.
   - `docs/LOOP_PLAYBOOK.md` covers the practices that worked.

## Deliverable and rules
- **Time:** anything you hand over must be buildable and gated by about **20:00 UTC**, so the team can blend and upload
  by about 22:00 UTC. Plan backwards from that.
- **Handover:** for your best lead, provide val and eval files in pool row order (`va_rowidx` = 479,090 rows;
  `ev_rowid` = 529,390 rows, both in `pool_r6_rg.npz`), the script, the gate numbers and leak notes, under a
  `## HANDOFF` heading.
- **Rules:**
  - No git commits, pushes, uploads or branch checkouts.
  - Never kill processes you didn't start.
  - No other team's prediction files. Rebuilding public code as our own model is fine.
- **Efficiency:** usage is limited, so use cheap tests, short outputs, and read large files selectively.
- **Finish** with a summary of at most 10 lines.
