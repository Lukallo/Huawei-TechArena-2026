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

---

# Part 2: scope extension (Luka via zero, ops #4, 9 Nov 13:25). Written ~13:45 UTC, before grids C and B were run

Disclosure: a smoke run of the new code was seen before writing this. It used seed 99, 400 users, 200 items, 8 worlds
and the 11 policies. It showed that `laneA_fv.3` makes exactly lane A's picks: lane A scores items in the history far
above novel items, so a 30% bonus never flips the pick. That is why `laneA_fv1` (fv = 1.0) was added. Seed 99 is not
used below.

## What is run (sweep.py `--grid C` and `--grid B`, at the commit that adds this part)
- **Grid C**: user model {U1 soft MNL + no-click, U2 hard threshold + argmax, U3 threshold + uniform pick, U4 MNL +
  position bonus 0.5 for the first-listed offer} × rivals {bots: popular, topscore, coclick; clones: clone1, clone2} ×
  collision rule {split, first-listed wins, nobody wins, fastest wins} = 32 worlds. Policies: baseline (= re-offer the
  recent favourite), compete_mnl, learner, laneA, laneA_mask, laneA_2nd, laneA_pen.5, laneA_mnlclone, laneA_L1,
  laneA_fv.3, laneA_fv1.
- **Grid B** (bot rivals unless named): offer fatigue 0.3, click fatigue 0.3, novelty (5% new items per round, boost
  1.0), crowding 0.5 with bots, crowding 0.5 with clones, item values (lognormal σ 0.7, public in the catalogue),
  adaptive clones (aclone1 and aclone2 retrain each round on their released responses). Policies: the grid C list
  plus laneA_w (maximise value × p).
- Reduced local grid: seeds 0, 1, 2; 1000 users, 400 items, 400 requests per round; 4 rounds; --workers 2 --threads 2.
  Metric and pairing are as in part 1. Under item values the share is value-weighted.

## Decision rules (fixed now)
1. **Most robust policy (default):** part-1 rules 1–3 (never > 0.010 below baseline in any world; best median regret
   within 0.005; then best worst-case regret), applied to the 39 worlds of grids C ∪ B. The part-1 result (21 v3
   worlds) is reported next to it. If the two disagree, the playbook default is the one that is eligible in BOTH
   world sets, with the better summed rank. If none is eligible in both, report that and recommend by median regret
   over all 60 worlds.
2. **Each policy's worst world:** reported (minimum share and worst regret, with the world).
3. **Mechanics questions (grid B), each a paired difference per seed:**
   - "re-offer the recent favourite" (baseline) vs laneA under offer fatigue / click fatigue / novelty;
   - laneA_fv.3 and laneA_fv1 vs laneA (future value vs myopic);
   - laneA_w vs laneA in B_values;
   - laneA_L1 vs laneA under adaptive clones (and grid C clone worlds).
   A difference counts when it is positive (or negative) on all 3 seeds with |mean| ≥ 2 SE (SE over seeds). Otherwise
   it is "no detectable difference".
4. **Switch rules:** as in part 1. The better policy must beat the default by ≥ 0.010 on every seed in the world group,
   and the rule must name the round-1 observable.

## Assumptions to state with the results
- In grid C the history is always the v2 generator. Only the market listener's rule changes.
- 'fastest' uses nominal latencies: baseline 0.1 s, offerlib policies 1.0 s, lane A family 2.0 s; rivals popular and
  recent 0.1 s, coclick 0.3 s, topscore 1.0 s, clones 2.0 s, adaptive clones 2.5 s. Ties go by the seeded random
  listing order, which is logged (`list_pos`, `credit_w`).
- Policies do not know the collision rule or the user model.

---

# Part 3: recent-first, the offerlib fix, KuaiRand-like worlds (written ~14:30 UTC, before these runs)

Context: on muthur's converted public data, KuaiRand showed every offerlib policy about 0.11 below baseline and lane A
losing to the `recent` rival. Grids C and B had already finished when this was written: C's rule picked baseline, B's
picked laneA_mask. Grid C's `compete_mnl` rows ran on the old offerlib; grid B's ran on the fixed one (the fix landed
while C was running).

Seen before writing this:
- **The offerlib bug.** `Model._fit` (plain Newton, no step control) diverges, with weights around 1e6, in c0_hi and
  beta_lo at seed 0. The fix adds step halving and leaves the base world's weights identical.
- **In-process checks, seed 0.** In two KuaiRand-like worlds (β 2.0, c0 2.2 / 1.8; β 2.0, γ 1.5, c0 2.2), the old and
  the fixed offerlib both converge, and greedy ≈ re-offer-last ≈ lane A as solo offers. So the collapse is NOT
  reproduced there.

## Runs
- **Policies.** New: recent-first with a relative margin m ∈ {0.05, 0.2, 0.5} (`recentfirst.<m>`). Re-run on every
  world with the fixed offerlib: greedy, compete.5, compete1, compete_mnl.
- **Worlds.** The 21 v3 worlds plus `kuai_weak` (β 2.0, c0 2.5) and `kuai_repeat` (β 2.0, γ 1.5, c0 2.5). Rivals are
  popular, recent and coclick.
- **Select:** seeds 0–2 at 1500/600/600. All 16 policies in the two kuai worlds. In the 21 v3 worlds, the cached
  (unchanged) lane-A, learner and baseline rows are kept and paired.
- **Confirm:** seeds 3–5. Recent-first variants plus the 9 confirm policies.

## Rules
1. **Default.** The part-1 rule over the 23 worlds, on select. Recent-first replaces the current recommendation
   (learner / laneA_mask) only if the rule picks a recent-first variant on select AND on confirm.
2. **Offerlib fix.** The fix "removes the collapse" if greedy/compete in c0_hi and beta_lo come within 0.05 of laneA
   (select means).
3. **KuaiRand-like collapse.** "Reproduced" if greedy/compete/compete_mnl are ≥ 0.05 below baseline on all 3 select
   seeds in a kuai world. Otherwise "not reproduced": the real-data collapse then has another cause, and muthur
   checks the compete logs' fitted weights (|w| > 100 means divergence).

---

# Deviation note (2026-11-09 ~15:30 UTC, after the independent review of f53b71df). Earlier parts are left as written.
1. **Part 2, rule 1 was never applied.** It says that if the C ∪ B result and the part-1 result disagree, the default
   is the policy eligible in both. Applied as written it picks `baseline`, which is trivially always eligible because
   it is compared with itself. I did not apply it; I recommended learner/laneA_mask instead. This is a deviation from
   the pre-registration. Reason: the C-grid cells that disqualify every strong policy are "clones + fastest wins"
   (baseline's 0.1 s nominal latency wins every tie) and "clones + nobody wins". Both are format rules that we will
   learn at the Challenge Introduction, so they are **switch-rule conditions, not default gates**. Under every
   other C cell and every B world, laneA_mask/learner are best or within 0.003.
2. **The learner never switched arms.** With ε 0.10 over 5 arms (~12 rows per non-prior arm per round at 600
   requests) and min_n 30 (slearn.py), its arm probabilities were 0.92 → 0.92 → 1.0 → 1.0 on the prior arm. Its
   results therefore measure laneA_mask plus exploration noise, not learning. **Primary default changed to
   `laneA_mask`.** The learner is "laneA_mask + exploration, with untested learning".
3. **The select/confirm flip was noise.** In h2_twin, laneA_mask − baseline per select seed was −0.059 / +0.018 /
   −0.021 (SE ≈ 0.023). The eligibility threshold (−0.010) sits inside that noise.
4. **Bug: requests ignored hist_days.** Requests started at T0 + 7 days in every world, so hist_long (14 d)
   requests fell mid-history (future clicks in the request histories) and hist_short (2 d) had a 5-day gap. Fixed:
   requests start at T0 + hist_days. hist_short and hist_long are re-run below (all 6 seeds). Other worlds are
   unchanged (v2 bit-identical, re-verified).
5. **Smaller fixes, from the review.**
   - The learner compares arms only on rounds where every allowed arm had positive probability. It used to give the
     prior arm the exploit rounds too.
   - Session steps are averaged per request before the SE.
   - The U4 position bonus goes to the first-listed NON-EMPTY offer.
   - The "1-tree GBDT in hist_short" note is wrong. I measured best_iter 1 at 800 users / 300 items with 2–3 days;
     the reviewer measured 14 at sweep size.

# Part 4 (written before running): can learning act? And the hist_* re-run
- **(a) Re-run hist_short and hist_long** with the timestamp fix. Seeds 0–2 with the 16 part-3 policies; seeds 3–5
  with the 12 confirm policies. 1500/600/600. The tables in ROUNDS §C2 are updated from these runs.
- **(b) Learning check.** Seeds 0–2, 1500 users / 600 items / **1000 requests**, the 23 worlds of grid R.
  Policies:
  - laneA_mask and learner (current defaults);
  - learner_n10 (5 arms, ε 0.10, min_n 10);
  - learner2_mnl (arms best-masked vs mnlclone, ε 0.20 in rounds 1–2, min_n 10);
  - learner2_rec (best-masked vs recent, ε 0.20, min_n 10).
  Reported: the per-world paired difference variant − laneA_mask per seed, and the share of rounds 3–4 offers not
  from the prior arm (did it ever switch).
- **Rule.** A variant "beats laneA_mask" if its median over the 23 worlds of the mean paired difference is > 0, AND
  its worst world mean is ≥ −0.010, AND in at least one world it is positive on all 3 seeds with mean ≥ 2 SE.
  Otherwise laneA_mask stays primary. Even a pass is "select only": adoption needs seeds 3–5.

# Part 5 (13 Nov 2026, written before running): full credit to duplicates, conditional on a click
FACTS (organisers' Phase 2 instructions, 13 Nov): round score = 100 x mean over rows of P(our item is chosen | a click
on the pooled slate); the pooled slate = all teams' valid items; several teams offering the same item EACH get its
full credit; release = all.
- **Sim.** `collision="full"` (credit weight 1 for every offerer of the chosen item; the choice is over the distinct
  pooled items + no-click, unchanged). Metric `cond_share` = mean over rows (and session steps) of expected credit of
  the row / expected non-skip choices of the row (expected values, no sampling; a row where no click is possible = 0).
- **Grid F** (`sweep.py --grid F`, 12 worlds, all `collision=full`, `release=all`): U1–U4 x {bots (popular,
  topscore, coclick), clones (clone1, clone2)}; F_U1_twin (clone0, clone1); F_U1_crowd (popular, recent, coclick,
  clone1, clone2); F_U1_bots_dyn and F_U1_clones_dyn (new items 5% per round, boost 0.5, drift 0.2).
  1500 users, 600 items, 600 requests per round, 4 rounds. Select seeds 0–2, confirm seeds 3–5. Paired.
- **Registered policies (12):** laneA, laneA_mask, laneA_mnlclone, laneA_2nd, baseline, recentfirst.05/.2/.5,
  greedy, compete.5, compete1, compete_mnl. **Exploratory, never eligible:** laneA_mnlfull (MNL expected credit
  under full credit with the heuristic rival model).
- **Per-policy value** in a world = mean over rounds of cond_share, then mean over the half's seeds.
- **R1 (general pick), per half.** Eligible = in no world is mean_s(policy − laneA) < −2 SE (SE = sd over the half's
  3 per-seed paired differences / sqrt 3). Pick = the eligible policy with the best median over the 12 worlds.
  A pick is adopted only if the SAME policy is picked on select and confirm.
- **R2 (the question: laneA_mask vs plain laneA).** D = median over worlds of mean_s(laneA_mask − laneA).
  - "mask beats laneA" iff D > 0 on both halves and laneA_mask is R1-eligible on both halves -> keep laneA_mask.
  - "laneA beats mask" iff D < 0 on both halves and laneA_mask is R1-ineligible on at least one half -> switch the
    default to plain laneA.
  - otherwise: no confirmed difference -> keep laneA_mask (status quo; no change the day before the final).
- If R1 adopts a policy other than laneA / laneA_mask, that is reported as a recommendation for Luka, not changed in
  code here.

## Part 5b (13 Nov ~12:20 UTC, written after part 5's results, before running this): conditional mask
Part 5 showed laneA_mask − laneA ≈ +0.05..+0.10 for deterministic users (U2/U3) but −0.03..−0.09 with clone rivals
(a twin worst). Hypothesis: under full credit, masking an item that rivals keep offering removes us from an item that
stays in the pooled slate anyway, and our substitute only adds to the denominator.
- **laneA_maskx** (exploratory): mask an item this user rejected from us only if no rival ever offered it to this user
  (release=all rows). Same grid F, same seeds and sizes, paired with the part-5 runs (same cache).
- **Rule.** laneA_maskx is a candidate default only if, on BOTH halves, it is R1-eligible vs laneA (no world below
  −2 SE) and its median over worlds exceeds laneA's. Even then it is a recommendation for Luka (new code the day
  before the final), not a change made here. Otherwise the part-5 verdict stands.

# Part 6 (13 Nov ~14:25 UTC, vincent, PR #61; written before any grid run; one smoke job F_U1_bots seed 0 was run to
# check the code, its numbers are not used): the lane A GBDT retrained for the official objective
FACTS: the official round score is P(our item chosen | a click on the pooled slate), full credit to duplicates. Our lane A
GBDT is trained on p(click) over every displayed row, no-click slates included. Under an MNL listener the score of a
greedy offer depends only on how well the model ranks the item's attraction relative to the other pooled items.
- **Variants** (each = plain greedy laneA, top-1 of the same 50 candidates; ONLY the fitted model changes;
  `sweep.py --grid F6`, `offer.OfferModel(target=...)`):
  - `laneA_choice` (**the candidate**): conditional logit. GBDT rows = slates with exactly one click and >= 2 rows;
    loss = -log softmax(z)[clicked] within the slate (LightGBM custom objective, `toolkit/gbdt.py` task "choice";
    early stop on the same time split with the mean choice NLL). No-click slates carry no label.
  - `laneA_clickcond` (exploratory, never adopted): the binary p(click) loss on the same click slates only.
  - `laneA_s1` (noise control, never adopted): laneA with GBDT seed 1.
- **Grid** F (12 worlds, collision full, release all), 1500 users, 600 items, 600 requests/round, 4 rounds; select seeds
  0–2, confirm 3–5; paired; metric cond_share (mean over rounds, per seed).
- **Pass rule (laneA_choice vs laneA), all three needed:**
  1. median over the 12 worlds of mean_s(choice − laneA) > 0 on BOTH halves;
  2. on each half, in no world is mean_s(choice − laneA) < −2 SE (SE = sd of the 3 per-seed differences / √3);
  3. net gain ≥ 2× noise, where gain = median over worlds of the 6-seed mean (choice − laneA) and noise = median over
     worlds of |6-seed mean (laneA_s1 − laneA)|.
  Fail any → KILL (laneA stays). A pass is a recommendation to marsellus, with an independent re-run requested.
- **Exploratory check (reported, not part of the rule):** the same three variants on `F_U1_bots_cold20`
  (cold_frac 0.2: 20% of request users have no history), seeds 0–5 — the cold-start question.
- **Cost (reported):** build time and inference time of laneA vs laneA_choice at 100k and 1M request rows on CPU
  (4 cores). Inference > ~60 s per 1M rows is a KILL regardless of the grid.
