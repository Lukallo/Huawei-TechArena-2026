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
2026-11-09 11:53 | Luka (marsellus builder) | venue/ one-typist scripts: bootstrap, profile, run.sh rungs r0-r4/policy/learn/calibrate, check.sh, test_e2e.sh, tarball | marsellus/venue | CLAIMED
2026-11-09 12:18 | Luka (marsellus builder) | venue/ one-typist scripts: bootstrap, profile, run.sh rungs r0-r4/policy/learn/calibrate, check.sh, test_e2e.sh, tarball | marsellus/venue | DONE e2e 28/28 PASS on synthetic 3000x2000 (venue/test_e2e.sh), r3/r4 are r2 placeholders; unreviewed
2026-11-09 12:49 | Luka (marsellus builder) | venue/ review fixes 1-9 (detach no-kill/--restart, hashed names, per-package installs, stdlib r0lite, ...) | marsellus/venue | DONE e2e 39/39 PASS at 5ad08784; unreviewed
2026-11-09 13:48 | Luka (marsellus builder) | venue/ readiness batch A6 A7 B5 C1 C2 C3 + value-ordered anytime (toolkit/anytime order=) | marsellus/venue | DONE e2e 50/50 PASS at 116c11d1; anytime 19/19, market 31/31; unreviewed
2026-11-09 14:25 | Luka (marsellus builder) | venue/ check scratch-folder collision fix | marsellus/venue | DONE e2e 51/51 PASS at f1b5a9cf (4 concurrent checks)
2026-11-09 15:41 | Luka (marsellus builder) | venue/ race fixes from winston (lock, naming, ckpt, guard, model_share, cores) | marsellus/venue | DONE e2e 57/57 PASS at 1d35c378; race_tests 6/6 SAFE (was 2/6)
2026-11-09 15:57 | Luka (marsellus builder) | venue/ thread caps for polars/rayon/BLAS/jemalloc | marsellus/venue | DONE e2e 59/59 PASS at 8afabe5e; N_THREADS=1 r2 build max 7 OS threads (20 with OMP-only cap on 4 cores)
2026-11-09 16:14 | Luka (marsellus builder) | venue/ mask (default), mnlclone, --value-col rungs + parity test vs market-v3 | marsellus/venue | DONE e2e 69/69 PASS at f27f41f8; parity 100% identical (mask/mnlclone 4 rounds x 2 worlds, value r1)
2026-11-09 16:23 | Luka (marsellus builder) | venue/ mask baked at build time + diagnose wrapper | marsellus/venue | DONE e2e 74/74 PASS at 24a7861c; parity baked mode 100% (8/8 rounds)
2026-11-09 17:01 | Luka (marsellus builder) | venue/ baked-mask label rules (--self/--own-only/--map, csv/tsv) | marsellus/venue | DONE e2e 86/86 PASS at d5deadfc; test_feedback 10/10; parity baked 8/8 at 100%
