# Scenario sweep: pre-registration (written 2026-11-09 ~13:30 UTC, before the reduced sweep was run)

Disclosure: before I wrote this file, one smoke run was seen: seed 0, a tiny grid (600 users, 300 items, 300 requests),
6 worlds, 12 policies. It showed that the learner beat plain laneA in `base`. That is why `laneA_mask` (the learner
without exploration) was added, to separate the effect of masking rejected items from the effect of learning. The
rules below were written after that run and are fixed from now on. The real runs use other world sizes, so their
worlds differ even for seed 0.

## What is run
- Code: `phase2/market/sweep.py` at the commit that adds this file. Worlds and policies are as listed in `WORLDS` and
  `POLICIES` there (21 worlds, 13 policies).
- **Select half (local, reduced grid):** seeds 0, 1, 2; 1500 users, 600 items, 600 requests per round; 4 rounds.
- **Confirm half:** seeds 3, 4, 5, same grid, for the four `h2_*` worlds (the clone question) and for the chosen
  default against `laneA`, `laneA_mask` and `baseline` in all worlds, if the local machine allows. Otherwise
  muthur's full sweep (seeds 0–5, 2000/1000/1000) is the confirmation.
- Metric: our expected choice share (MNL probabilities with split credit, with skips removed in typed worlds), as a mean
  over the 4 rounds, per (world, seed, policy). Every comparison is paired: same world, same seed, same rival and noise
  streams.

## Decision rule for the default policy
1. **Eligible:** the policy is never more than 0.010 below `baseline` in any world (mean over seeds).
2. **Rank:** median over worlds of regret, where regret = the policy's share minus the best policy's share in that
   world.
3. **Choose:** among eligible policies within 0.005 of the best median regret, the one with the best worst-case regret.
4. The knobs are the ones in the policy's name (λ, rank, ε = 0.10 in rounds 1–2 for the learner, z = 1).

## Clone question (red-team item 2): does a 2nd/3rd-best item or the rival penalty help against clone rivals?
- For each `h2_*` world and each policy X in {laneA_2nd, laneA_3rd, laneA_pen.5, laneA_pen1, laneA_mnlclone,
  learner}, take the per-seed paired difference X − laneA.
- **"X helps against clones" (select)** holds when the difference is positive on all 3 seeds AND its mean is at least
  2 SE, with the SE taken over seeds. That is the noise rule from CLAUDE.md: net gain at least 2 times the measured
  noise.
- **Confirmed** when the same holds on seeds 3–5. Only a confirmed result goes into the playbook as a switch rule.
- The collision rate of laneA (share of our offers that some rival also offers) is reported per world.
- Secondary: the same difference in the non-clone worlds measures what clone-avoidance COSTS when rivals are not
  clones. A switch rule must state that cost.

## Switch rules ("if round-1 feedback looks like X, switch to Y")
Each rule is derived from a world group where the chosen default is not the best policy. A rule is written only
when the better policy beats the default there by at least 0.010 on every select seed. It must name the
observable signal that identifies the world from round-1 feedback (release=own or release=all).

## Not decided by this sweep
Absolute share levels (the listener is ours, not the venue's), and anything about real data.

## Amendment 1 (9 Nov, during the select run; no results of hist_short / later worlds had been seen)
The select run crashed at job 27/63 in `hist_short`: lane A's `OfferModel.fit` fails on any history of 3 days or less
(ARPACK zero matrix, because the vectors are fitted on clicks before a 3-day GBDT window). The fix is in
`agents/lanea_lib.fit`: when the history spans < 6 days, the windows shrink to train = span/2 and early-stop = span/6.
Nothing changes for spans of 6 days or more. That covers all worlds except hist_short, so the 26 cached jobs stand.
The rules above are unchanged. Effect: in hist_short every lane-A-based policy and clone runs with a 1-tree GBDT.
