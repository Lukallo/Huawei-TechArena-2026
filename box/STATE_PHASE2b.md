# Huawei TechArena 2026 Phase 2: lead state (marsellus, updated 2026-11-09 ~12:00 UTC)

> **READ FIRST (Adarsh, 9 Nov ~11:00 UTC): this branch is retired. `main` is the Phase 2 branch now.**
> `phase2-lead` was merged into `main` (PR #33). This file now lives at `coord/STATE_PHASE2b.md` on `main` and already
> includes the 10:44 scenario-sweep commit. Read `AGENTS.md` and
> `coord/notes/2026-11-09_adarsh-to-luka_main-is-phase2-now.md` on `main`. Claim work in `coord/CLAIMS.md`, use one
> `<name>/<topic>` branch per PR, and don't self-assign roles. Tomorrow's muthur rehearsal may still run from this
> branch; after it, commit only to `main`.

Successor file to `box/STATE_PHASE2.md` (claude-dev ed7365f). Read both. Branch: `phase2-lead` (`phase2` is blocked by
Luka's old `phase2/agent-simulator` ref). Channel: ops #4. Chain: Luka → zero → marsellus → boxes. **Everything for
Luka goes through zero** (`[marsellus → zero] DECISION: …` with options, a recommendation and a deadline; ops CLAUDE.md @509d007).
Final: Dublin, 14–15 Nov, check-in 10:00 Irish time on 14 Nov. **No agent operates on the venue VM.**

## Phase 2 format (FACT, organisers' webinar slides 6 and 8; zero relayed it in ops #4 on 9 Nov, marsellus checked the PDF)
Our agent and rival agents each offer ONE item to the same simulated listener, and the listener responds. Four rounds:
develop → submit models → evaluate on new data → responses released → learn. Phase 1's p(click | H, i) is the building block.
This supersedes the UNVERIFIED hint in STATE_PHASE2 §2.

## Done (all on phase2-lead, every piece independently reviewed or self-tested)
| Piece | Path | Status |
|---|---|---|
| Anytime inference wrapper | `toolkit/anytime.py` | 16/16 tests; 8 review defects fixed (5bfcc50) |
| Validation gate | `toolkit/valid.py` | 12/12 tests; 5 review defects fixed |
| Loader, GBDT template, slate net, distill helper | `toolkit/{load,gbdt,slatenet,distill}.py` | Tested on CPU. **slatenet has never run on a GPU** |
| Cheat sheets (4 pages) | `toolkit/CHEATSHEET.md` | Includes the day-1 leak check and the pinned install line |
| Package request | ops `drafts/2026-11-08_huawei-phase2-accept.md` (zero owns it); our record is `toolkit/PACKAGE_REQUEST.md` | Asked zero to add "lightgbm with CUDA": the **PyPI lightgbm wheel has no CUDA** (verified) |
| Offline wheelhouse | muthur `~/work/nesto/huawei/wheelhouse`, MD5SUMS md5 fdd33b2c… | 17/17 OK, 50 wheels, 1.5 GB. Offline py3.12 venv install verified by muthur. **Install from `toolkit/requirements-venue.txt` only** (two pandas wheels) |
| Rehearsal kit | `rehearsal/` (RUNBOOK, make_rounds, score, example_submission, distill_test) | 7 review defects fixed (7ec5f98). Spec posted to muthur |
| Presentation skeleton | `toolkit/PRESENTATION.md` | 8 slides plus Q&A prep |
| Marketplace toy simulator | `rehearsal/marketplace.py` | Phase 1 listener parameters. Toy finding: re-offering own recent clicks beats co-click > random > popular |


## Phase 2 builds (9 Nov; shared interface `phase2/INTERFACE.md`)
| Lane | Path | Status | Key numbers (synthetic only) |
|---|---|---|---|
| A: offer scorer (SVD taste + co-click candidates, LightGBM p(click)) | `phase2/offer/` | Reviewed; fixes a93ed51 | Single offer chosen 0.58 vs 0.40 re-offer last vs 0.14 popular (oracle 0.80); AUC 0.75 |
| C: marketplace v2 + round harness, rivals, baseline/compete/learner agents, ROUNDS.md | `phase2/market/` | Reviewed; fixes a93ed51; 31/31 tests | Learner 0.358 mean share vs baseline 0.327; the rival penalty knob doesn't help |
| A as market agent | `phase2/market/agents/laneA/` | Works; set `TK_REPO` | Round 1, seed 5: share 0.45 vs 0.29 best rival |
| B: SASRec (next + choice heads, GPU self-test) | `phase2/sasrec/` | CPU-tested; **review pending** | Slate AUC 0.73 vs 0.51 popularity. Phase 1 real data: sequence-only 0.53, so blend only |

## Next steps (in order)
1. Watch ops #4 for muthur's rehearsal results (10 Nov 18–24 UTC; spec v2 = `rehearsal/RUNBOOK.md` top + `phase2/market/ROUNDS.md`). Fold them into the cheat sheet (time targets, errors) and the presentation.
2. Independent review of lane B. Then a blend test A+B on the market (CPU), and the GPU smoke test if Vast is approved (DECISION posted, deadline 11 Nov 12:00).
3. Lane A on the real Phase 1 data (muthur, 11–12 Nov, 48 cores): calibrate single-offer probabilities; compare with the B+L22 features.
4. Presentation: add the Phase 2 approach (scorer, competition-aware policy, round learner with IPS), plus one slide on TIGER/HSTU.
5. **Scenario sweep for lane C** (zero, ops #4, 9 Nov 09:33, at Luka's request). Run the market over many worlds and choose
   the default policy by its worst-case or median share, not its best in one world. Axes:
   - user behaviour: generator parameters ±50%, a popularity-bias world, a novelty-seeking world;
   - rivals: popular, best-score, co-click, a copy of our own policy, an adaptive mix;
   - data regime: history length, cold-start share 0/20/50%, catalogue size, how much is released per round;
   - semi-synthetic worlds from public logs (MovieLens-1M, Amazon Beauty, RetailRocket, KuaiRand), used **offline only**
     to choose the design; nothing trained on them ships.
   **First check the competition rules on outside data** (docs/huawei_faq.pdf, the organisers' email) and post the
   finding. Post dataset URLs and sizes before muthur downloads anything. Output: a world × policy table, the chosen
   default with its knobs, and "if round-1 feedback looks like X, switch to Y" lines for the playbook. Compute: muthur,
   inside the 48-core allocation. It must not delay the 10 Nov rehearsal.
6. Final cheat-sheet pass: the venue round loop for offers (adapter from the on-site format to INTERFACE in the first 30 min).

## Operating rules learned on 8–9 Nov
- Self-schedule with a background Bash `sleep N; echo CHECK-IN` (≤2 h; ≤1 h while jobs run). **Never** send_later, create_trigger or register_repo_root: they block on a prompt. zero's 3-hourly watchdog is the backstop.
- Read ops #4 cheaply: `issue_read get_comments perPage 1 page N` (count known comments).
- The stop hook demands a clean tree: commit WIP snapshots labelled "unreviewed".

## Scheduled
- **10 Nov, muthur:** 17:30 setup by the muthur agent, 18:00–23:00 human rounds (Luka alone is fine), 23:00 measurements.
  Agent part: the curve (`score.py --curve`) and the distill kill test (pre-registered: KEEP iff AUC gap ≤ 0.002 and ≥ 10× faster).
  muthur posts results in ops #4; marsellus folds them into the cheat sheet (time targets, errors) and the presentation.

## Open
- ACCEPT reply and package email: Luka sends (zero tracks it). Attendees and VM operators: unknown.
- The GPU path (slatenet bf16, xgboost cuda, faiss-gpu with CUDA 12 libraries on a CUDA 13 driver) is first run at the venue.
  It's on the cheat sheet as a risk.
- The isolated inference VM's packages, GPU, and whether model load counts against the limit: asked in the package email.
