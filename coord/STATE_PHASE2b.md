# Huawei TechArena 2026 Phase 2: lead state (marsellus, updated 2026-11-14 14:00 UTC)

> 9 Nov: `phase2-lead` was merged into `main`, and `main` is now the Phase 2 branch. This file moved from `box/` to `coord/`; Phase 1 paths now live under `phase1/`. Work rules for every agent: `AGENTS.md`. Claims: `coord/CLAIMS.md`.

Successor file to `box/STATE_PHASE2.md` (claude-dev ed7365f). Read both. Branch: `phase2-lead` (`phase2` is blocked by
Luka's old `phase2/agent-simulator` ref). Channel: ops #4. Chain: Luka → zero → marsellus → boxes. **Everything for
Luka goes through zero** (`[marsellus → zero] DECISION: …` with options, a recommendation and a deadline; ops CLAUDE.md @509d007).
Final: Dublin, 14–15 Nov, check-in 10:00 Irish time on 14 Nov. **No agent operates on the venue VM.**

## Phase 2 format (FACT, organisers' webinar slides 6 and 8; zero relayed it in ops #4 on 9 Nov, marsellus checked the PDF)
Our agent and rival agents each offer ONE item to the same simulated listener, and the listener responds. Four rounds:
develop → submit models → evaluate on new data → responses released → learn. Phase 1's p(click | H, i) is the building block.
This supersedes the UNVERIFIED hint in STATE_PHASE2 §2.

## Done (merged to main via phase2-lead, every piece independently reviewed or self-tested)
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

## Status at 14 Nov 14:00 UTC (on site; round 1 running, round 2 16:00-19:00)
**Round 1** submitted by Luka with **venue-v2.1** (846aeec9, plain lane A). Labels after 15:30.
**Code for round 2: venue-v2.3** = main 6e6f6dd0, tarball fingerprint `aefbfb7a81fa065c5cc67e375b0c93e6` (MANIFEST minus
VERSION). Defaults are pick-identical to venue-v2.1 on round 1 (75,000/75,000). Switches, all OFF, all independently reviewed:
`cold_k` (#86: never-seen users -> top-20 smoothed CTR prior 300, spread by user hash), `VENUE_TRAIN_DAYS` (#103: force
round 1's short regime if the 8-day standard regime checks worse), `appeal_alpha` (#86: stays 0, winner's curse on argmax).
Decisions at 15:30 on the round-1 labels, rules pre-registered: `phase2/appeal/DECIDE_R2.md`, `COLD_R2.md`; scripts
`decide_r2.py`, `eval_regime.py`, `labels_to_jsonl.py`. Runbook: `coord/notes/2026-11-14_marsellus-to-luka_round2-runbook.md`.
Rehearsal on an 8-day synthetic history: build 13 s, check_local PASS 29.8-34.1 s for default / cold_k 20 / VENUE_TRAIN_DAYS=99.
**Round-1 data facts** (`coord/notes/2026-11-14_marsellus-to-team_round1-data-facts.md`): 5,000 users x 15 rows, 9-13 Jan;
feedback 99,998 three-item slates 6-8 Jan, click rate 0.39 -> 0.21 -> 0.15 by day (falls with a user's event index, #91);
936 never-seen users = 18.7% of rows (round 1 gave them all ONE item); 521 catalogue items arrive mid-round, none in feedback;
item appeal dominates (item CTR within-slate AUC 0.670 vs click taste 0.551; lane A 0.653).
**Dead today (pre-registered):** #73 cold-start item scores, #70 Rocchio skip taste, #71 exposure, #69 vectors (no pass beats
SVD-12), #68 CatBoost, #90 re-offer past click (re-measure on labels), #100 capped blend, appeal_alpha=1 (review).
#91/#89 rank-weighted / decayed CTR improve the blend's slate_acc but the blend is off: round-3 candidate only after an
argmax-level check on labels.
**Merged today:** #60 #67 #78 #81 #82 #86 #87 #103. Open: #88 (AGENTS.md conflict, Adarsh). Organiser answers (#67): data may
leave the VM (`venue_data/round-N/`), rounds are AVERAGED, model load counts inside 240 s.
**Open:** labels + submitted zip off the VM at 15:30 (Luka); branch deletion (Luka, 403 here); scoring-box packages
question (#77); tags venue-v2.2/2.3 exist only locally (this session can't push tags).

## Status at 13 Nov 14:40 UTC (final starts 14 Nov 10:00 Irish)
**The organisers' real format (PDF, 13 Nov) replaced our assumptions.** model.zip with `solution.py` `predict(data_dir,
batch_size)` generator; 4-min clock incl. model load; a duplicate rowid or off-catalogue item STOPS the run; outside
`[valid_from, valid_to)` = 0; score = P(our item chosen | click on the pooled slate), **full credit to every team offering
the same item**; 4 rounds summed; feedback has NO team column.
**Release: `venue-v2` = main 6392155e** (#59): `venue/solution/` (solution.py + guard, build_zip.sh, check_local.py),
3 independent reviews (last: safe to submit). Policy = **plain greedy laneA** (pre-registered winner under full credit,
PR #60; mask fails vs clones; maskx needs a team column). Plan-B tarball fingerprint (`make_tarball.sh --ref venue-v2`,
MANIFEST minus VERSION) = `a8b410bc4efc7c98487fc50dc7d2a62b` (marsellus ×2, muthur). Cheat sheet on main f3c43be6 (#62).
**Open:** DATA_FORMAT.md int-vs-str ids (Luka; `ID_OUTPUT`/`ROWID_OUTPUT` at the top of solution.py); vincent's model
retune (adopt only after a paired fullcredit re-check + check_local + review → venue-v2.1). venue-v1 is superseded.

**Negative results tonight (slide 9):** audience-view new-item scorer (= shuffled control), ATU taste ideas I1/I4/I5 (all FAIL),
SASRec real-data blend (1/3 worlds), recent-first fallback (synthetic). Real KuaiRand (6.5 events/user): recent-first beats
lane A by ~0.04 (muthur B2). MovieLens laneA = baseline was a harness time-out (fixed by #52), not a result.
**Lessons:** run every "ready to merge" e2e on branch + current main (two integration bugs were invisible on the branch alone); gates must bootstrap over fits as well as users and compare against a shuffled-column control; every automatic
policy switch in the diagnostic failed a review → advisory only; "fastest wins → r0" was wrong (popularity 0.06–0.10 vs mask
0.41–0.62), now "stay on mask; r1 --fast only with ≥ 50 % collisions".
**Build time (CPU):** ~30 s at 1M GBDT rows, 2–4 min at 5M; oversubscription 8–28× slower → build alone. GPU at Thu drill.
**Phase 1 write-ups:** `coord/notes/2026-11-09_marsellus-to-team_phase1-writeups.md` (ATU, MCMF; no finalist write-ups).
**Next:** Wed review fixes only; Thu drill (GPU path, build time on GPU) + walkthrough; Fri tarball from `venue-v1`.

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
