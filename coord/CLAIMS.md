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
2026-11-09 14:08 | Luka (winston) | Independent Luka-alone test + break tests of marsellus/venue (READINESS C5 race conditions, C6 data/machine quirks, C1 check.sh) | winston/ope-solver (findings in ops #4) | CLAIMED
2026-11-09 14:08 | Luka (winston) | Red-team 9 + 12: SNIPS/doubly-robust off-policy evaluation and a per-item-cap assignment solver behind policy() (phase2/policy/) | winston/ope-solver | CLAIMED
2026-11-09 16:51 | Luka (winston) | Red-team 9 + 12: SNIPS/doubly-robust off-policy evaluation and a per-item-cap assignment solver behind policy() (phase2/policy/) | winston/ope-solver | DONE ope.py + solver.py, 34/34 tests; OPE at 1000 req/eps 0.1 can't rank arms (best arm 36-46% vs 71% keep-default), needs n*eps>=1500; auction solver LP gap 0.000%, 100k x 50 in 1.5 s; pre-registered cap-on-mask confirm FAIL (results/CAP_confirm.md)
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
2026-11-09 11:55 | Luka (marsellus builder) | Market v3 sim options, clone/H3 rivals, stateless learner, scenario sweep (phase2/market/; part of the 10:44 sweep claim) | marsellus/market-v3 | CLAIMED
2026-11-09 12:17 | Luka (marsellus, datasets builder) | Public-dataset adapters (Last.fm-1K, ML-1M, KuaiRand, Yambda, RetailRocket, Amazon Beauty) -> Phase 1 rows + INTERFACE histories + fitted market world, offline design use only (phase2/data/) | marsellus/datasets | CLAIMED (on branch only: brief said no main push / no PR)
2026-11-09 12:17 | Luka (marsellus, datasets builder) | Public-dataset adapters (phase2/data/) | marsellus/datasets | DONE adapters + fixtures, test_adapters 113/113, RUN_ON_MUTHUR.md ready; rule note coord/notes/2026-11-09_marsellus-to-team_outside-data-rules.md (verdict: unaddressed)
2026-11-09 15:00 | Luka (marsellus builder) | Market v3 sim options, clone/H3 rivals, stateless learner, scenario sweep + extension grids (phase2/market/) | marsellus/market-v3 | DONE default = stateless learner (laneA_mask equal); clone 2nd-best only vs twin; offerlib fit + lane A short-history bugs fixed; 53/53 tests; phase2/market/ROUNDS.md §C2, sweep_results/
2026-11-09 16:00 | Luka (marsellus builder) | Market v3 + sweep: review fixes | marsellus/market-v3 | DONE (revised after independent review) primary default = laneA_mask; learner = laneA_mask + exploration (learning did not help, part 4); hist_days timestamp bug fixed; prereg deviation declared; 55/55 tests
2026-11-09 11:50 | Luka (marsellus builder) | Offer scorer v2: catboost/auto GBDT chain, typed heads + objectives, new-item scorer, gated time/skip/whole-history features, fresh-process serve (phase2/offer/, toolkit/gbdt.py) | marsellus/scorer-v2 | CLAIMED (recorded on the branch; the brief said not to push main or open a PR)
2026-11-09 14:20 | Luka (marsellus builder) | Offer scorer v2 | marsellus/scorer-v2 | DONE AUC 0.7543/0.7550 vs v1 0.7467/0.7507 (seeds 0/1); paired chosen rate -0.005/+0.009 (mixed); phase2/offer/README.md; needs independent review
2026-11-09 15:30 | Luka (marsellus builder) | Offer scorer v2 review fixes | marsellus/scorer-v2 | DONE default extra=() (v1 features) after the seed-bagged chosen-rate gate FAILED on both seeds (D -0.0010 / +0.0099); n_seeds bag; routing / observe / fallback fixes
2026-11-09 19:30 | Luka (marsellus) | New-item scorer "audience view" (idea credited to ATU's public Phase 1 repo), gated on the paired chosen rate | marsellus/audience | CLAIMED
2026-11-09 19:30 | Luka (marsellus) | User taste = mean of all clicked item vectors (I1), seed-averaged item vectors (I4), recency feature for all users (I5) vs current SVD taste, gated; muthur job | marsellus/taste-ab | CLAIMED
2026-11-09 19:30 | Luka (marsellus) | build.py wall time at 1M / 5M GBDT rows (CPU) + subsample flag if > 10 min; eval_policies INVALID label for timed-out agents | marsellus/buildtime | CLAIMED
2026-11-09 21:00 | Luka (marsellus) | New-item scorer "audience view" | marsellus/audience | DEAD scorer alone FAILs (−0.0136/−0.0051); +features formal PASS but = shuffled control (+0.0034±0.0045); rare-item AUC 0.511→0.532; off by default, draft PR #51
2026-11-09 21:40 | Luka (marsellus) | build.py wall time at 1M / 5M GBDT rows + eval_policies INVALID label | marsellus/buildtime, marsellus/harness-invalid | DONE 1M rows ~30 s, 5M rows 104-249 s CPU (10-min rule not triggered, no --max-rows); oversubscription 8-28x slower; ~1.35 GB RAM per 1M rows; INVALID label PR #52 (market 62/0)
2026-11-09 22:10 | Luka (marsellus) | Taste A/B: all-click taste (I1), aligned seed-averaged SVD (I4), whole-history repeat (I5) | marsellus/taste-ab | DEAD all FAIL the pre-registered chosen-rate gate (I1 +0.0028 P 0.97/0.79; I4 −0.025; I5 −0.011 vs shuffled; combo −0.029); off by default, draft PR #53
2026-11-09 23:15 | Luka (winston) | Independent Luka-alone test + break tests of marsellus/venue (READINESS C5 race conditions, C6 data/machine quirks, C1 check.sh) | winston/ope-solver (findings in ops #4) | DONE #39 merged @ 4e7d56c1 after green on ab2b04a9: races 6/6 SAFE, feedback 15/15, quirks 95/95; #46 @ a5ea25b3 green (advisory-only, POLICY always mask); kits in venue_breaktests/ (PR #45)
2026-11-10 00:45 | Luka (marsellus) | Small venue fixes from the docs check: last-mask vs running --detach, bootstrap VENUE_PY without VENUE_OFFLINE, stale WORLD/POLICY SETTING text | marsellus/venue-fixes | CLAIMED
2026-11-10 11:15 | Luka (marsellus) | Cheat sheet p3 as a linear numbered sheet (git clone + deploy key first, scp plan B, core/optional wheels order), decision tables on a separate page | marsellus/linear-sheet | CLAIMED
2026-11-10 11:15 | Luka (marsellus) | READINESS.md: tick verifiably done items with sha/source | marsellus/readiness | CLAIMED
2026-11-10 15:40 | Luka (marsellus) | READINESS tick-off | marsellus/readiness | DONE 11 items ticked with sources, PR #57 merged
2026-11-10 15:40 | Luka (marsellus) | Linear cheat sheet p3 | marsellus/linear-sheet | DONE S1-S34 tested from an empty home on venue-v1, decisions on p3b, PR #58 (supersedes #55)
2026-11-10 13:35 | Luka (marsellus) | (correction) the two DONE lines above stamped 15:40 were written at 13:34 UTC | - | NOTE
2026-11-13 12:05 | Luka (marsellus) | Phase 2 real format: solution.py predict(data_dir) generator + valid_from/valid_to/catalogue/dedupe guard + model.zip build + local check (asks a, c) | marsellus/solution | CLAIMED
2026-11-13 12:05 | Luka (marsellus) | Policy re-run under full credit to duplicates, conditional on click (ask b) | marsellus/fullcredit | CLAIMED
2026-11-13 13:45 | Luka (marsellus) | Phase 2 real format: solution.py + guard + model.zip + check_local (asks a, c) + cheat sheet (d) | marsellus/venue-v2 | DONE PR #59 @ 979ec2ef; 3 independent reviews (last: safe to submit); test_solution 23/23; check_local PASS, 0 invalid/dup/off-catalogue
2026-11-13 13:45 | Luka (marsellus) | Policy re-run under full credit to duplicates (ask b) | marsellus/fullcredit | DONE plain laneA (pre-registered winner); mask fails vs clones; PR opened
2026-11-14 11:15 | marsellus (agent) | repo cleanup: delete dead code/docs not used by venue build, CI tests or cheat sheet; no moves of live files | marsellus/cleanup | CLAIMED
2026-11-14 11:31 | marsellus (agent) | repo cleanup | marsellus/cleanup | DONE PR #78: 16 dead files deleted (-2232 lines), 3 docs re-pointed; CI 4/4, test_solution 28/28, e2e CHECK PASS on main and branch; venue-v2.1 fingerprint unchanged
2026-11-14 11:38 | Tanmai (Claude) | #72 baselines on real round-1 feedback: lane A vs most-recent click vs recent-first vs popularity, held out by time, split by history length | tanmai/baselines | CLAIMED
2026-11-14 11:43 | Nihal (nihal) | Real-data round tools: profile_round.py at round open, review_round.py on released labels, dump_preds.py, + Claude Code handoff (nihal/) | nihal/round-tools | CLAIMED
2026-11-14 11:44 | Nihal (nihal) | Real-data round tools + Claude Code handoff (nihal/) | nihal/round-tools | DONE test_round_tools 14/14; profile_round on real round-1 input OK (cold share 0.187, 0 zero-valid rows, sha256 clean); review_round not yet run on real labels; PR pending
2026-11-14 11:50 | Anish (Pickle) | Finalist pitch deck (8 slides + backup) in Claude Slides, Huawei-webinar style, facts from the 14 Nov decision recap; does not edit toolkit/PRESENTATION.md (#76 stays open) | - (artifact, link in DONE line) | CLAIMED
2026-11-14 11:48 | marsellus (agent) | #73 cold-start users (no clicks): size on round-1, then better-than-popular-now variants, paired chosen share on held-out cold rows | marsellus/coldstart | CLAIMED
2026-11-14 11:45 | Adarsh (Claude) | #71 exposure: test whether a user's past-impression profile predicts within-slate choice beyond taste on round-1 feedback; only if yes, exposure features behind a switch in phase2/offer/offer.py + paired chosen-share check | claude/funny-darwin-a44icu | CLAIMED
