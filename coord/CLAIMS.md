# Claims (append only)

Rules: `AGENTS.md` §2. Check this file and the open PRs before starting anything. Add one line per claim at the
bottom, and a second line when it ends. Never edit or delete a line.

Format: `YYYY-MM-DD HH:MM | who (agent) | what | branch | CLAIMED`, then `... | DONE <result> / DEAD <why> / DROPPED`.

The first lines below were carried over on 9 Nov from `coord/STATE_PHASE2b.md` ("Phase 2 builds" and "Next steps"),
so the work already in flight is visible here.

2026-11-09 10:40 | Luka (marsellus) | Lane A offer scorer: SVD taste + co-click candidates, LightGBM p(click) (phase2/offer/) | phase2-lead | DONE reviewed, fixes a93ed51
2026-11-09 10:40 | Luka (marsellus) | Lane B SASRec with next and choice heads (phase2/sasrec/) | phase2-lead | CLAIMED (independent review pending)
2026-11-09 10:40 | Luka (marsellus) | Lane C marketplace v2, round harness, rivals and agents (phase2/market/) | phase2-lead | DONE reviewed, 31/31 tests
2026-11-09 10:40 | Luka (marsellus + muthur) | Timed rehearsal on muthur, 10 Nov 18:00-23:00 UTC; results into the cheat sheet and presentation | - | CLAIMED
2026-11-09 10:40 | Luka (marsellus) | Lane A on the real Phase 1 data on muthur (11-12 Nov): calibrate single-offer probabilities | - | CLAIMED
2026-11-09 10:40 | Luka (marsellus) | Presentation: Phase 2 approach slides (toolkit/PRESENTATION.md) | - | CLAIMED
2026-11-09 10:40 | Tanmai | Rival bots and a mini arena (job #6) | tanmai/phase2-rival-bots | DROPPED duplicate of lane C (PR #31 closed)
2026-11-09 10:40 | Tanmai | Onsite runbook and round strategy draft | tanmai/phase2-runbook | DROPPED duplicate of rehearsal/RUNBOOK.md (PR #32 closed); strategy to be written after the brief
2026-11-09 10:44 | Luka (marsellus, zero) | Scenario sweep for lane C: market over many worlds, choose the default policy by worst-case/median share (coord/STATE_PHASE2b.md next step 5) | phase2-lead | CLAIMED
2026-11-09 08:55 | Luka (zero) | GPU smoke test: one-shot H100 run of every GPU path (packages, faiss, GBDT GPU/CPU, SASRec fp32/bf16, slatenet, inference timing, LightGBM CUDA build) + HTTPS-only Vast driver (toolkit/gpu_smoke/) | zero/gpu-smoke | CLAIMED (built on ccr-fdb26a2e-vre4sq before the claims file existed)
2026-11-09 11:39 | Luka (zero) | GPU smoke test (toolkit/gpu_smoke/) | zero/gpu-smoke | DONE run 1 on H100 SXM with a CUDA 13.0 driver, ~1.15 USD, results in toolkit/gpu_smoke/RESULTS.md
2026-11-09 10:05 | Luka (zero) | Phase 2 scenario playbook: format/scoring hypotheses, venue schedule, round plan, model ladder, 17 situations (toolkit/SCENARIOS.md) | zero/scenarios | CLAIMED (written on ccr-fdb26a2e-vre4sq before the claims file existed)
2026-11-09 11:39 | Luka (zero) | Phase 2 scenario playbook (toolkit/SCENARIOS.md) | zero/scenarios | DONE draft; marsellus owns it from here
2026-11-09 12:10 | Luka (marsellus + sub-agent) | venue/ scripts: bootstrap.sh (<10 min, offline wheelhouse), profile.sh, run.sh <rung r0-r4|policy|learn|calibrate> with --fast, check.sh; tmux-safe detached jobs with log+checkpoint; fresh-process timing gate; scripted end-to-end test from a fresh clone | marsellus/venue | CLAIMED
2026-11-09 12:10 | Luka (marsellus + sub-agent) | Offer scorer v2: --lib cat/xgb/lgb --device gpu/cpu (CatBoost GPU default), objective-agnostic P(play/skip/replay) + --objective, new-item scorer, time/skip features (red-team 1,6,8) | marsellus/scorer-v2 | CLAIMED
2026-11-09 12:10 | Luka (marsellus + sub-agent) | Market v3: typed events, new items, taste drift; clone/strong rivals (H2) vs fixed bots (H3); stateless learner (propensities from hash); rival-penalty re-test; scenario sweep table (red-team 2,3,8) | marsellus/market-v3 | CLAIMED
2026-11-09 12:10 | Luka (marsellus + sub-agent) | SASRec v2: typed-event (skip/replay) input, full-catalogue CE, H100 budget table, numpy export for fast inference; lane A+B blend test (red-team 4,7,11) | marsellus/sasrec-v2 | CLAIMED
2026-11-09 12:10 | Luka (marsellus + sub-agent) | Outside-data rule check, then adapters + numbers on 2-3 public interaction logs (Last.fm-1K / MovieLens-1M / KuaiRand; Yambda if licence allows), downloads via muthur after URLs/sizes posted | marsellus/datasets | CLAIMED
