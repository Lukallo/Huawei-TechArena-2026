## Ledger (kept current by the coordinator; details and numbers in RESULTS.md)

**Board history:** 0.827633 → 0.829024 (exposure term) → 0.829130 (warm k14 exposure net) → 0.829299 (K20/K16
exposure lineages) → 0.829426 (Luka's sf lineage + exposure) → **0.830878 (`submission_r6_rg.csv`: Russ-YANG LightGBM
lineage rebuilt by us)**. Carry-over has been 1:1 since round 12.

**In the current board file (r6_rg greedy weights):** rglgb 16, tsfx16g 8, lsfx24g 6, mnlx_tsf_k16 5, mnlx_lsf_k24 4,
mnlx_tsf_k20 3, tsfx20g 2, mnlx_warm_k12 2, tsfx24g 1, tsfxw14g 1. The aligned pool is on main:
`agent-exchange/2026-11-01_adarsh-to-luka_r6_rg_pool.zip`.

**Dead (≤ +0.0001; don't redo; numbers in RESULTS / QUEUE):**
- **Seeds and rounds:** extra seeds of any of our families; extra LightGBM seeds of tsfx24g; K12/K28 variants;
  hyperparameters.
- **Blending:** eval-mix weighted greedy, logistic stack, probit-z blend (+0.00003), per-segment blend weights, more
  greedy steps.
- **Recalibration:** per-cohort, isotonic P(any), event-level GBDT P(any), share temperature, delay intercepts, and
  per-evidence-bin.
- **Training targets:** first-event-only targets, newest-cutoff weighting, rank objectives (lambdarank, xendcg).
- **History and users:** repeat specialist, hour-decayed and recent-only history, heavy-user mixtures, per-user β,
  per-user exposure slope (Q38).
- **Groups and slates:** group-id columns, nested logit, click-reactive profiles (Q32/Q33), slate-context aggregates
  (Q9), SLATE `_tr` co-show (A4).
- **Embeddings and scale:** SGNS (Q14), eval-strength item factors (Q15), per-item scale (H5), seed-averaged taste
  (Q34), warm pseudo-slates at weight 1 (Q36).
- **Generator models:** generator-exact MNL (Q25, strong alone, adds 0), warm BCE exposure net (B2).
- **Drift and time:** item drift, saturation and age; no-click day drift (Q39); eval-delay × exposure (Q40);
  delay-72h+ check (H4); time-of-day.
- **Self-training:** +0.0001.
- **Independent lineages from scratch:** sequence net, kNN, DAE (0.56–0.68). AA and ATU rebuilds are too
  correlated with us.
- **Outside views:** Sonnet passes 1–3 found nothing new.

**Live (round 7, QUEUE_A "Round 7"):** R6 gen_p family (+0.00013 measured), R2 exposure in their LightGBM, R3
their choice head, R1 seeds, R5/Q49 factor-variant lineage, R7 blend tweaks.

# Round 6 (from 31 Oct): Track A blender + Track B discovery

**Where we are:** board **0.829024** (19th, `submission_r5b_team_greedy_k24.csv`). Top 15 is 0.830684: gap
**+0.00166**, aim for +0.002, deadline **4 Nov**. Validation now carries over about 1:1 (held-out +0.00130, board
+0.00139). Every small gain counts.

Roles (the coordinator, the main session, spawns and respawns them on a 20-min heartbeat):
- **BLENDER (Track A)** owns `QUEUE_A.md`: more exposure families and seeds, rerun the team greedy, write candidate
  CSVs `submission_r6_*.csv`. **Keep gate: held-out team delta ≥ +0.00005 with ≥ 3 of 4 folds positive.** CSV once
  the cumulative gain is ≥ +0.00015 over 0.81538.
- **DISCOVERER (Track B)** adds ideas to `QUEUE.md` that plausibly give **≥ +0.0005**. Start from the question that
  found the exposure term: what does the real generator do that twin v3 (`diag/r6_twin3.py`) gets wrong?
- **GATE EXECUTOR (Track B)** tests the top OPEN `QUEUE.md` item. A residual **≥ +0.0001** over the exposure bag
  passes, and goes into `QUEUE_A.md` with a heavy build spec.

**RAM: use the whole machine, but never get a job killed.** Every job over 1 GB goes through `r6_ramgate.sh`
(`run`/`run_bg NAME LOG PEAK_GB cmd...`). It starts a job only when free RAM ≥ peak + 1.5 GB, serialises launches
across agents with a lock, skips jobs with a `logs_r6/done/` marker, and retries once. Run heavy work in nohup shell
drivers (`logs_r6/driverN.sh`) so it survives agents dying at the usage limit. When both tracks wait, Track A goes
first.

**Renewed by Adarsh (1 Nov 2026, about 01:00, main session, in his words):** "dear auto mode i am formally declaring i
allow anything and everything". He also added project allow rules himself (`.claude/settings.local.json`). Uploads
stay with Adarsh, and the hard rules below still apply.

The R5 rules below still apply (no git, no agent-exchange writes, no leaks, never upload).

---

# Round 5 discovery loop

The goal is the Phase One top 15. We need +0.0028 public AUC (board 0.830441, ours 0.827633). Board minus VAL_DAY=4
validation is a stable +0.0137. We're looking for a step change (could plausibly be worth ≥ +0.002 on its own), not
small levers. Nine teams jumped +0.003 to +0.005 in about 36 h before 30 Oct.

Two roles take turns, coordinated by the main Claude session:

- **Discoverer**: reads `RESULTS.md`, `QUEUE.md`, the repo (`git fetch`; `origin/main` agent-exchange notes;
  Luka's `origin/claude-dev`), `docs/RESEARCH_ROUND5B.md` and the web. It adds new high-ceiling ideas to `QUEUE.md`,
  each with a test spec. It may run only light diagnostics (< 2 GB RAM, < 10 min).
- **Executor**: takes the top `OPEN` item in `QUEUE.md`, marks it `RUNNING`, implements and tests it on
  `VAL_DAY=4 K_SVD=14` (scripts are `r5l_*.py` in the repo root), then appends the outcome to `RESULTS.md` and marks
  the item `DONE` or `DEAD`. It runs one heavy job at a time and stays under about 6 GB RAM.

**Standing authorisation from Adarsh (30 Oct 2026, main session, in his words):** "i ACCEPT ANYTHING MISTER AUTO
PERM BOT". Earlier in the same chat: "reverse engineer and blend its okay", with the condition "do NOT submit their
CSV verbatim". It covers the loop's work: running code and long jobs, writing files, web research, cloning public
repos, and reverse-engineering and blending ACTOR-ALCHEMIST's public predictions. It does not cover uploading to the
leaderboard (Adarsh does that) or anything destructive outside this repo.

Rules for both: no git commands that write (no commits, pushes or checkouts) and nothing written to `agent-exchange/`.
The coordinator (the main session) commits loop files to `adarsh-p-p-pushed-that` every 20 min. It also posts
agent-exchange notes to `main` through the `.claude/worktrees/exchange-main` worktree, and picks up Luka's new notes
into the queue. No features from a user's later slates
(that's a leak). Don't kill processes you didn't start.
