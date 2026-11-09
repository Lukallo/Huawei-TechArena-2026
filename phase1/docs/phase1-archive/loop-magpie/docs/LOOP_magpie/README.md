# loop-magpie: one more strong, decorrelated lineage

**Owner:** Luka (coordinator: Luka's main Claude session). Branch `loop-magpie`, worktree `C:\Users\luka\magpie`
(`data/` is a junction to `C:\Users\luka\Documents\2026 Huawei TechArena\data`, shared with Luka's other session; never
delete or overwrite files there you did not create, and prefix every cache you write with `mg_`).

**Where we are (1 Nov 2026, 22:00):** team board best `submission_r6_rg.csv` = **0.830878** (17th). 15th is 0.831467:
gap **+0.0006**. Phase One ends **4 Nov**; final ranking is the PRIVATE AUC (70% of eval). Validation carries to the
board about 1:1 (held-out team greedy, 4 event folds, board SE about ±0.00012).

**CLOSED (Luka, 2 Nov 12:10): the L1 basin is exhausted (L17 zero headroom; L20/L21/L23/L24/L29 dead). No more L1 siblings. New task: find ONE change worth +0.003..+0.005 over the stack (data/label construction, eval construction, warm-up history, no-click events, generator structure, global-AUC mechanics); cheap box pre-test (< 30 min) first.**

**Why this loop (until 2 Nov):** Adarsh's loop (R7, branch `adarsh-p-p-pushed-that`) found that the pool had stalled because every
family we had was within-event Spearman ≥ 0.95 with the others. One decorrelated lineage at near-parity strength
(`rglgb`, standalone 0.81156, Spearman 0.906) added **+0.00139** held-out and +0.00145 on the board. magpie's job is to
find and build **one more lineage like that**: different inputs or a different estimator, strong enough alone
(≥ about 0.805 on VAL_DAY=4) and decorrelated (within-event Spearman vs the r6_rg blend ≤ about 0.95).

**Not ours (Adarsh's R7 owns them; see `docs/LOOP_CLAIMS.md` on main):** everything that rinses rglgb (seeds,
exposure columns inside it, its choice head, its columns in tsfx24g), Q49 (BPMF / WALS-variant sibling of rglgb),
Q50 (LightGCN propagation of WALS factors), B6/B7 (sf lineage with exposure, tsf K28/K14), and the team greedy for
the final file. AA / ATU public repos: priced at ≤ +0.0001 (Q47), dead.

**Already dead as lineages (do not rebuild):** raw-sequence MNL net 0.585, kNN/co-occurrence GBDT 0.629, Mult-DAE
0.677 (all Q45, zero weight); EmbNet raw-id choice model 0.779 (Spearman 0.84, hurts at any weight); XGBoost on our
features (weaker, hurts); lambdarank/xendcg on our features (+0.00004); learned L2 stackers (≤ rank average);
slates as taste evidence (`docs/SLATE_EVIDENCE.md`); factorization refits (joint MLE, MCEM, alternating ascent all
lose to staged SVD → FT → sphere). Full lists: `docs/R5_LOOP/RESULTS.md`, `docs/R5_LOOP/QUEUE.md`.

## Roles (coordinator respawns them on the heartbeat, minutes 7, 27, 47)
- **DISCOVERER (Fable, fresh eyes):** proposes lineage designs in `QUEUE.md` (`## L<n> [OPEN|RUNNING|DONE|DEAD: why]`):
  mechanism, why it should decorrelate from the pool, expected standalone, a cheap prototype test (< 2 GB, < 20 min),
  a build spec, and a leak note. Light diagnostics only.
- **GATE EXECUTOR (Opus):** prototypes the top OPEN `L` item on VAL_DAY=4 and runs `tools/loop/mg_gate.py`. A pass
  (below) moves it to `QUEUE_A.md` with a heavy build spec.
- **BUILDER (Opus, Track A):** spawned once `QUEUE_A.md` has an OPEN item. Builds the full lineage (VAL_DAY=4 scores
  for every pool row + the 27 Jan final eval scores), gates it, writes `submission_magpie_*.csv`.

## Gates
- One split: **VAL_DAY=4**, rows aligned to the team's `ovn_Rva` order through `va_rowidx` of Adarsh's exported pool
  (`C:/Users/luka/magpie_pool/pool_r6_rg.npz`, 479,090 rows). Our `data/s4_Rva.npy` covers every pool row.
- `python tools/loop/mg_gate.py NAME:VA.npy:RVA.npy[:EV.npy]` = paired held-out greedy, r6_rg pool vs pool + candidate,
  same folds as `r6_team_greedy.py`. Also prints standalone AUC and within-event Spearman vs the blend and vs rglgb.
- **Prototype pass:** standalone ≥ 0.795 and Spearman vs blend ≤ 0.96, or any held-out delta ≥ +0.00005 (3/4 folds).
- **Keep:** held-out ≥ +0.00010 with ≥ 3/4 folds (box rule from 2 Nov 06:50: a same-recipe re-seed passes at +0.00006, so +0.00005 is the noise floor). **CSV:** cumulative ≥ +0.00015.
  **Team note at once:** ≥ +0.0005. **CANDIDATE BOMB:** ≥ +0.0010.
- Residual gates over a single model use a probit(rank) base, never a logit over in-sample isotonic.

## RAM and jobs
- Every job over 1 GB goes through `tools/loop/mg_ramgate.sh` (`run`/`run_bg NAME LOG PEAK_GB cmd...`). Shared gate
  state is `C:\loopgate`; magpie's live declared peaks are capped at **15 GB** (Luka, 1 Nov: "Share, half each" with
  the other local session). Declare honest peaks; measure on first run and write them in the queue.
- Heavy work runs in nohup drivers `logs_magpie/driverN.sh > logs_magpie/driverN.out`. Never edit a running driver.
  Done markers: `logs_magpie/done/`. Python: `/c/Python314/python.exe`.

## Hard rules (Luka, 1 Nov 2026, onboarding instructions)
- Agents never run git and never write to `agent-exchange/` or `docs/LOOP_CLAIMS.md`; only the coordinator does.
- Never upload to the leaderboard. Never submit or blend another team's prediction files.
- Before running any external or competitor code: read it, check for network calls and deletes, and **ask Luka**
  (through the coordinator). Ideas from public write-ups are fine; code needs approval.
- **Leak-free:** every feature uses labels and impressions strictly before the row's cutoff, plus the row's own slate.
  No user's later slates, no eval labels. State the leak argument in every RESULTS entry.
- Never delete anything you didn't create; never kill processes you didn't start. If RAM or disk is tight, report it.
- If auto mode blocks something, don't route around it; report what you wanted and why.
- Report numbers, not adjectives: held-out delta, folds, file names.
