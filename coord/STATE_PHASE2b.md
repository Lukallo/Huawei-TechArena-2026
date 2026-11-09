# Huawei TechArena 2026 Phase 2: lead state (marsellus, updated 2026-11-09 ~12:00 UTC)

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

## Next steps (re-planned 9 Nov 12:10 UTC after zero's 10:14–11:37 posts and the red-team review; deadline Fri 13 Nov 18:00 UTC)
**Rehearsal: ON HOLD** (Luka). The `rehearsal/` kit stays intact; zero gives ≥2 h notice if a slot is picked.
**Venue workflow:** clone (or scp a tarball) → run `venue/` scripts by hand. Luka may be alone.

| # | Lane (branch) | Owner | Status |
|---|---|---|---|
| 1 | `venue/` scripts: bootstrap (<10 min, offline), profile, run.sh per rung (`--fast`, `--detach`), check (fresh-process ≤ 0.5× the limit), e2e test from a fresh clone, tarball | sub-agent, `marsellus/venue` | running |
| 2 | Scorer v2: CatBoost/XGBoost GPU switch, objective-agnostic P(play/skip/replay), new-item scorer, time/skip features | sub-agent, `marsellus/scorer-v2` | running |
| 3 | Market v3: typed events, new items, drift; clone rivals (H2) vs bots (H3); stateless learner; scenario sweep | sub-agent, `marsellus/market-v3` | running |
| 4 | SASRec v2 (typed events, full-catalogue CE, numpy inference) + A+B blend test | sub-agent, `marsellus/sasrec-v2` | running |
| 5 | Outside-data rule check → public dataset adapters (Last.fm-1K / MovieLens-1M / KuaiRand / Yambda?) → muthur job | sub-agent, `marsellus/datasets` | running |
| 6 | Cheat sheet (GPU facts, one person, no /tmp), presentation skeleton + speaker notes | marsellus, `marsellus/docs` | done, PR |
| 7 | Next, after 1–5: red-team 9 (SNIPS/DR OPE), 12 (per-item cap solver), the overnight pack (laptop analysis of released responses + heaviest training config), laptop kit list, independent reviews of every lane | marsellus | queued |

**GPU facts (H100, CUDA 13.0 driver, 9 Nov):** CatBoost GPU best/fastest → XGBoost GPU → LightGBM CPU (the PyPI wheel
has no CUDA). SASRec fp32 (bf16 worse). faiss-gpu works. Details in `toolkit/gpu_smoke/RESULTS.md`.
**Roles:** TBD (`coord/ROLES.md`, Luka and Adarsh).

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
