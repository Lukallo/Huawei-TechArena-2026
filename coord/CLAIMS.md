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
