# Huawei TechArena 2026 Phase 2: lead state (marsellus, updated 2026-11-10 ~00:05 UTC)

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

## Status at 10 Nov 00:05 UTC (zero merges for Luka on "ready to merge #N @ sha" in ops #4)
**Merged to main (80505c2b):** #38 docs, #44 READINESS, #42 scorer-v2, #40 datasets, #47 market-v3, #39 venue,
#46 diagnose (advisory only), #48 runbook (cheat sheet p3, WALKTHROUGH). **Release tag `venue-v1` → 80505c2b**, pushed by
muthur (cloud sessions cannot push tags). Content fingerprint `md5(tk/MANIFEST.md5)` = `4ed7a8aa16a76393b032fddcde7063a7`
(tarball md5 changes per build: VERSION has the build time). Luka builds the tarball Fri: `venue/make_tarball.sh --ref venue-v1`.
**Default policy everywhere: `mask`** (baked at BUILD time, `--feedback F --self LABEL`). Exploration 0 %. SASRec out.
Short history (span ≤ 3 days) → r1; thin (< 10 events/user) = NOTE only. Diagnostic POLICY is always mask; CANDIDATE lines
are decided by hand. Never r0 for speed.
**Open:** #52 harness INVALID label (ready, small); drafts #43/#51/#53 are negative-result records (not for merge).
**Wed fixes (small):** `last mask` vs a running `--detach` build; bootstrap with VENUE_PY but not VENUE_OFFLINE installs
into it; stale "WORLD … -> POLICY SETTING" text in venue/README and diagnose docstring.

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
