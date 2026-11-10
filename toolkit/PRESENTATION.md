# Finalist presentation: 10 slides plus speaker notes (Phase 2)

**Facts (Final Agenda, `toolkit/SCENARIOS.md` §0a):** the top 6 are announced Sun 16:30 and the talks run 17:00–18:30.
Round 4 (14:00–16:00) overlaps prep, so **the deck must be complete before Round 4**. Plan for ~15 min of talk plus Q&A,
**delivered by Luka alone if needed.** Fill every `[SAT NIGHT]` slot from the logs on Saturday night; nothing is typed
from memory.

**Rule: every number on a slide needs a source**: a round log, a feedback file, `ledger.jsonl` or a results file in the
repo. Each number below carries its source in `[src: ...]`; the source tags stay in this file, not on the projected
slide. `[CHECK]` = the number is only in a status file or a PR description, not in a results file: say it with the
caveat or drop it. Every synthetic number is labelled "synthetic" on the slide.

**Jury framing (field scan, 9 Nov; `toolkit/SCENARIOS.md` §0a):** Huawei values "efficient over sophisticated" and clear
trade-off reasoning. So the deck leads with the **baseline → gain ladder** (each rung with its measured gain) and the
**runtime budget** (fresh-process seconds vs the limit), not the model zoo. "Top 6" vs "Top 8" finalists is
unconfirmed: plan for either.

| # | Slide (≈1.5 min each) | Fill from |
|---|---|---|
| 1 | The problem | webinar slides 6 and 8 (`coord/STATE_PHASE2b.md`, Phase 2 format) |
| 2 | What we carried over from Phase 1 | `README.md`, `phase1/box/DEBRIEF_2026-11-04.md` |
| 3 | Our agent in one picture, plus the gain ladder | `phase2/offer/README.md`, `venue/README.md`, `phase2/market/ROUNDS.md` §C2 |
| 4 | Round plan and why | `toolkit/SCENARIOS.md` §0b |
| 5 | Results by round | round logs `[SAT NIGHT / SUN]` |
| 6 | Learning from feedback | overnight notebook `[SAT NIGHT]` |
| 7 | Efficiency | `venue/README.md` "Build time", `phase2/offer/README.md` §5, `toolkit/WALKTHROUGH.md` §11, `toolkit/gpu_smoke/RESULTS.md`, `check.sh` logs |
| 8 | Validation discipline | `phase2/offer/gates/ledger.jsonl`, `phase2/market/ROUNDS.md` §C2, PR #51, `venue/diagnose.py` |
| 9 | What didn't work | PRs #43, #51, #53, #45; `phase2/market/ROUNDS.md` §C2 |
| 10 | The field and next steps | reading list, `coord/notes/2026-11-09_marsellus-to-team_phase1-writeups.md` |

---

## Slide 1. The problem
- "Which item should your agent offer?" One offer per listener. Rival agents offer to the same listener, and the
  simulated user picks one or nothing. Four rounds; responses are released between rounds.
  [src: webinar slides 6 and 8, as recorded in `coord/STATE_PHASE2b.md` "Phase 2 format" and `toolkit/SCENARIOS.md` §0]
- Our framing: a **choice under competition**, not plain click prediction.
- "Improve quality **and efficiency** with each round." [src: webinar slide 8, `toolkit/SCENARIOS.md` §0]

**Notes.** "The task was to pick one item for each listener, while other teams' agents offer theirs to the same person.
So the question isn't only *will this user like the item*. It's *will they choose ours over the others, or over
nothing at all*. There were four rounds. After each one, we got back how users responded to our offers, and we could
change our model before the next round. The organisers also said each round should improve quality and efficiency, so
we treated running time as part of the job from the start."

## Slide 2. What we carried over from Phase 1
- Phase 1: a click model, p(click | history, item). We qualified in the top 15 (counted public AUC 0.832914).
  [src: `README.md` line 3; `phase1/box/DEBRIEF_2026-11-04.md` line 4]
- What carried over: user taste from history, re-click behaviour, exposure bias (the only Phase 1 signal that held on
  the public board was an exposure-taxonomy lift). [src: `phase1/box/DEBRIEF_2026-11-04.md` line 11]
- What we built new for Phase 2: an offer scorer that picks one item per user, a practice market with rivals, and
  one-command venue tooling. [src: `coord/STATE_PHASE2b.md` "Phase 2 builds"]

**Notes.** "Phase 1 was click prediction. We built a click model that put us in the top 15. Phase 2 tells us to use
that model as the building block. So the core idea carried over: read a user's history and estimate how likely they
are to take an item. The scorer itself we rebuilt for this task, because now we pick one item rather than rank many.
Three lessons came with us. Taste is visible in what people clicked before. People click again on things they already
like. And what a user clicked depends on what they were shown, so raw popularity is biased."

## Slide 3. Our agent in one picture, plus the gain ladder
- Picture: **candidates** (recent clicks, co-click neighbours, taste kNN, new items) → **scorer** (LightGBM p(click)
  on 15 features) → **policy `mask`** (best item, minus items this user already rejected or skipped from us) →
  **anytime writer** (a valid fallback offer for every user first, then model upgrades, most valuable users first).
  [src: `phase2/offer/README.md` "v1 design" and §3; `venue/README.md` rungs table (`r2`, `mask`)]
- The GBDT runs on CPU in the shipped bundle. CatBoost/XGBoost GPU is measured on an H100 but not wired into the venue
  build: `[THU DRILL]`. [src: `venue/README.md` "Build time" (branch `marsellus/buildtime`); `toolkit/gpu_smoke/RESULTS.md`]
- SASRec was built and tested, and it is **not** in the shipped agent (slide 9). [src: `coord/STATE_PHASE2b.md` "SASRec out"]
- **Gain ladder (synthetic, solo chosen rate, seed 0):** popular 0.136 → re-offer last click 0.403 → our scorer 0.589
  (oracle 0.802). [src: `phase2/offer/README.md` v1 results]
- **Against rivals (synthetic market, 21 worlds, median share):** re-offer baseline 0.322 → lane A 0.394 → `mask`
  0.399; worst case vs baseline −0.044 → −0.003. [src: `phase2/market/ROUNDS.md` §C2 sweep table, pooled column]

**Notes.** Walk left to right. "First we gather about fifty candidates per user: what they clicked recently, what
people with similar clicks took, items close to their taste, and new items. A gradient-boosted tree model scores each
one. The policy takes the best item, but skips anything this user already turned down from us. And the writer makes
sure every user has a valid answer within seconds, then upgrades as time allows, so the time limit can't leave users
empty. On synthetic data each step paid: popularity reached 0.14, re-offering the last click 0.40, our scorer 0.59. In
the market with rivals, masking added little on average but cut our worst case from minus four points to almost zero."

## Slide 4. Round plan and why
- R1: strong and valid. **Exploration 0 % by default**; at most 3 % only if requests × ε ≳ 1500.
  [src: `toolkit/SCENARIOS.md` §0b; `coord/STATE_PHASE2b.md` "Exploration 0 %"]
- R2: assume no round-1 feedback yet (round 1 ends 15:30, round 2 starts 16:00): same model, more data and time.
  [src: `toolkit/SCENARIOS.md` §0b]
- Overnight: analyse rounds 1–2 responses on the laptop (calibration, rival model, off-policy estimates).
- R3: exploit the best gated change. R4: frozen, small gated changes only, timed dry run. [src: `toolkit/SCENARIOS.md` §0b]
- Why no exploration: at ~1000 requests per round, picking an arm by its off-policy estimate found the true best arm
  only 36–46 % of the time (ε 0.1, unbiased estimators) vs 71 % for keeping the default.
  [src: `phase2/policy/results/OPE_n1000.md` "Decision check" on branch `winston/ope-solver` (PR #45)]

**Notes.** "We didn't explore in round 1. Under competition, every user who gets a worse offer is a user the rival
wins, and with about a thousand requests a round, the logged data is too thin to tell close options apart. Our own
test showed that choosing by estimate found the best option well under half the time. So round 1 is our strongest
safe model. We assumed round-1 responses might not arrive before round 2. The real learning step was overnight, using
the released responses. Rounds 3 and 4 exploit, and round 4 is frozen, because I'm also building this talk."

## Slide 5. Results by round
- Table: round · our share / accept rate · change made · gate result. `[SAT NIGHT / SUN]` [src: round logs, `scores.tsv`]

**Notes.** Read the table. Name one change per round and its measured effect, and say which differences are below 2 SE
(noise). `[SAT NIGHT / SUN]`

## Slide 6. Learning from feedback
- What the released responses taught us: calibration (slate → single-offer probability), rival collisions, new items.
  `[SAT NIGHT]` [src: overnight notebook, `run.sh diagnose` output]

**Notes.** One concrete lesson from the feedback, with its number. `[SAT NIGHT]`

## Slide 7. Efficiency
**Measured before the venue (laptop, CPU, synthetic data):**
- **Build (training) time, lane A GBDT on CPU:** 28–32 s at 1.03M GBDT rows, 104–137 s at 5.09M (1–2 threads).
  Inside our 10-minute rule, so no subsampling. [src: `venue/README.md` "Build time" on branch `marsellus/buildtime`
  (350f47be, not yet on `main`)]
- **Oversubscribed cores slowed LightGBM 8–28×**, so we build alone or set threads to the free cores.
  [src: same section]
- **Fresh-process inference** (imports + model load + predict, one process): 1.62 s for 2,934 users (3,494 users/s
  after load). [src: `phase2/offer/README.md` §5]
- **`check.sh` on the `mask` bundle:** 20,000 requests, agent wall 3.8 s against a 60 s limit; PASS needs ≤ 0.5 × the
  limit. [src: `toolkit/WALKTHROUGH.md` §11]
- **GPU headroom (H100, synthetic):** CatBoost GPU fits 7M × 300 in 27.3 s; model load ≤ 0.03 s for 100k users.
  [src: `toolkit/gpu_smoke/RESULTS.md` runs 1 and 2]

**At the venue (slots):**
- Time limit `[SAT]`; fresh-process seconds per submitted bundle vs the limit `[SAT NIGHT]`; users/s `[SAT NIGHT]`;
  build time on the VM data `[SAT NIGHT]`; GPU used or not `[SAT NIGHT]`.
- "Every submission passed `check.sh`" `[SAT NIGHT]`: say it only if `scores.tsv` shows PASS for every submitted bundle.

**Notes.** "Efficiency was part of the brief, so we timed everything in a fresh process, the way the organisers run
it: imports and model loading included. Before the final, training took about half a minute at a million rows and
about two minutes at five million on a laptop CPU. Inference for three thousand users took under two seconds. Our
pre-flight check runs the exact bundle in a clean process with no network, and only passes it if it finishes in half
the time limit, because the organisers' machine may be slower than ours. One surprise: when other jobs shared the
cores, training got eight to twenty-eight times slower. So at the venue we never trained two things at once. Here are
the numbers from the day." Read the slots.

## Slide 8. Validation discipline
- **Pre-registered:** the rule is written to `ledger.jsonl` and committed before the run. [src: `phase2/offer/gates/ledger.jsonl`;
  `phase2/offer/README.md` §4 record-keeping note]
- **Paired, with select / confirm halves:** same users, rivals and noise for both arms; a change must win both halves.
  [src: `phase2/offer/README.md` §4; `phase2/market/ROUNDS.md` §C2]
- **Many worlds, judged on the worst case:** 21 simulated worlds × 6 seeds, including copies of our own model as
  rivals. [src: `phase2/market/ROUNDS.md` §C2]
- **Lesson 1: AUC is not the decision.** Two feature groups passed the AUC gate (+0.0076 on seed 0), but the
  chosen-rate gate, with between-fit variance counted, failed on both seeds (z −0.33 and +1.48). Same-feature refits
  change 23–42 % of picks. [src: `phase2/offer/gates/ledger.jsonl` lines 23, 27, 28; `phase2/offer/README.md` §4, §6]
- **Lesson 2 (9 Nov): bootstrap over model fits, and compare with a shuffled-column control.** A new-item scorer
  formally passed (+0.0062, P 0.93 / 1.00), but its control with the new columns shuffled gained about the same in
  round 1; against that control it was +0.0034 ± 0.0045, i.e. noise. **Rejected.** [src: PR #51; `phase2/offer/README.md`
  on branch `marsellus/audience`]
- **Lesson 3: automatic switches failed review.** Five review rounds found wrong automatic switches in the round-1
  diagnostic, so it is advisory only: it always says `mask` and prints candidates for a person to decide.
  [src: `venue/diagnose.py` docstring line 54; `venue/README.md` "decision #46, after review 5"]
- Ideas tried vs kept: see slide 9 (five tried, none kept); kept: `mask` over plain lane A.

**Notes.** "We decided by testing, not by intuition. Before each experiment we wrote down the rule and committed it,
so we couldn't move the goalposts. We compared paired versions on the same simulated users and asked for a win on two
separate halves. We tested across twenty-one simulated worlds, including rivals that are copies of us, and took the
policy that's robust across them, not the one that wins one simulation. Three lessons. First, a better accuracy score
didn't mean better choices: two features passed on accuracy and failed on what users would actually pick. Second, an
idea once passed our gate formally, but a control with the same columns shuffled gained just as much, so we rejected
it. Since then every gate bootstraps over model refits and beats a shuffled control. Third, we let a tool switch
policy automatically. Five reviews in a row found a wrong switch, so now a person decides."

## Slide 9. What didn't work
All synthetic unless marked. Each was pre-registered and stays off by default.

| Idea | Result | Verdict | Source |
|---|---|---|---|
| **Audience view** as the new-item scorer (item = taste of who played it minus taste of who was offered it). *Idea from ATU's public Phase 1 write-up; none of their code used* | Scorer alone −0.0136 / −0.0051 (select / confirm), FAIL. With GBDT features: formal PASS, but equal to its shuffled control (+0.0034 ± 0.0045) | not adopted | PR #51; `phase2/offer/gates/ledger.jsonl` on `marsellus/audience` |
| **All-click taste, aligned seed-averaged SVD, whole-history repeat** (ATU ideas I1, I4, I5) | I1 +0.0028 (P 0.97 / 0.79), I4 −0.0248, I5 −0.0107 vs shuffled control, combined −0.0292 | all FAIL; on real data nothing passes 2 of 3 worlds, and I4 costs ~0.02 real-label AUC | PR #53; `phase2/offer/gates/ledger.jsonl` on `marsellus/taste-ab`; real worlds `results/2026-11-09_taste_ab_muthur/` on branch `muthur` (8d27e90a) |
| **SASRec blend** with lane A | Synthetic: +0.0015 / +0.0022 AUC, below 2× the noise cost: FAIL. **Real data** (MovieLens, KuaiRand, Yambda): passed 1 of 3 worlds; the pre-registered bar was 2 of 3 | out of the agent | PR #43; `phase2/sasrec/PREREG_real.md` on `marsellus/sasrec-v2`; real result `results/2026-11-09_sasrec_real_jobC/<world>_blend.txt` on branch `muthur` (8d27e90a; worlds built before the adapter leak fix, see its README) |
| **Recent-first fallback** (offer the best of the last 3 clicks unless the model's top item clearly beats it) | Synthetic: won only one half, median regret −0.015 / −0.024, worst −0.07..−0.10 (novelty): not adopted. **Real KuaiRand** (6.5 events/user) favoured it by ~0.04 share | a short-history rule, not the default | `phase2/market/ROUNDS.md` §C2 part 3; KuaiRand: recent-first 0.278 vs lane A 0.237 median share, `results/2026-11-09_market-v3_jobB2_fixed/SWEEP_real_fixed_kuairand.md` on branch `muthur` (6f43599f) |
| **"Fastest answer wins ties → ship popularity"** | Popularity 0.06–0.10 share vs `mask` 0.407–0.620 in fastest-wins worlds with bot rivals | rule changed: stay on `mask` | winston, PR #45: `phase2/policy/results/FASTEST.md` @ 74b3029 (raw output of `venue_breaktests/fastest_market_check.py`; popularity 0.060–0.104, mask 0.338–0.620) |

Backup negatives, if asked: the heuristic rival penalty (+0.0015 / +0.0022 / −0.0014, inside the noise;
`phase2/market/ROUNDS.md` §C H1) and bf16 SASRec on the H100 (slower, and −0.045 AUC; `toolkit/gpu_smoke/RESULTS.md`).

**Notes.** "Here's what we tried and dropped; it shows the method. Two came from another team's public Phase 1
write-up, from ATU, and we credit them. Their audience-view idea for new items lost on its own. Combined with our
model it passed our gate, but a shuffled control did just as well, so we dropped it. Three of their taste ideas all
failed in our setting. Our sequence model, SASRec, helped a little on synthetic data, below our noise bar, and on real
public data it passed in one of three worlds where we required two. A recent-first fallback lost on synthetic data,
but real KuaiRand data favoured it, so we kept it only as a rule for users with very short histories. And we had a
rule that if the fastest answer wins ties, ship plain popularity. A teammate tested it: popularity got six to ten
percent of choices against forty to sixty for our default. We changed the rule."

## Slide 10. The field and next steps
- SASRec: built, CPU and H100 tested, slate AUC 0.73 vs 0.51 popularity (synthetic); not shipped (slide 9).
  [src: `phase2/sasrec/README.md` confirm results; `toolkit/gpu_smoke/RESULTS.md`]
- With more time: generative retrieval and sequence transducers (TIGER, HSTU), aimed at new items, where our scorer is
  weakest (Phase 1: rare items AUC 0.68 vs 0.81, ATU's measurement). [src: `coord/notes/2026-11-09_marsellus-to-team_phase1-writeups.md` F5]

**Notes.** "We built a sequence model and kept it out, because it didn't pass our bar on the data we had. With more
time we'd look at generative retrieval in the style of TIGER and HSTU, for the new items. That is where any item-history
model is weakest: an item with few clicks has little to learn from."

---

## Q&A prep
- *Why not one big neural model?* Under a time limit, a GBDT with a fast fallback was safer, and it trains in about
  half a minute at a million rows on CPU [src: `venue/README.md` "Build time"]. The sequence model never passed its
  gate, so it isn't in the agent.
- *How did you handle competition?* We simulated rivals, including copies of our own model. Our best item collided with
  a copy's 70–77 % of the time; masking items the user had rejected beat plain lane A in all 4 clone worlds
  (+0.012..+0.042, 6/6 seeds). [src: `phase2/market/ROUNDS.md` §C2]
- *How do you know a gain is real?* Paired comparisons, select and confirm halves, a shuffled-column control, rules
  committed before the run. [src: `phase2/offer/gates/ledger.jsonl`]
- *How did you use AI tools?* On laptops only, for code and analysis. People typed every VM command. [src: `AGENTS.md` §7]

## Fact-check log (10 Nov, against `main` 8203787f and the PR branches)
Fixed (the earlier skeleton said something the repo contradicts):
- Slide 3 "GBDT on GPU": the venue build is LightGBM on CPU; GPU is not wired into lane A (`venue/README.md` "Build time").
- Slide 3 "optional SASRec blend" and slide 10 "SASRec (used)": SASRec is out (`coord/STATE_PHASE2b.md`).
- Slide 3 "competition-aware policy": the default is `mask`; competition switches are decided by hand (`toolkit/SCENARIOS.md` §1).
- Slide 4 "R1 + ≤ 3 % exploration": the default is 0 % (`toolkit/SCENARIOS.md` §0b). "R2 adapts to rivals": R2 assumes no feedback yet.
- Q&A "blended in only where it passed the gate": it never passed.
- Speaker note 2 "the Phase 1 model is the core of our scorer": the scorer was rebuilt; the idea carried over.
- "Fastest wins" mask range: winston's table (ops #4, 9 Nov 20:16) gives 0.407 and 0.620; rounded, that is the
  0.41–0.62 in `coord/STATE_PHASE2b.md` and `toolkit/SCENARIOS.md`. The deck shows the unrounded 0.407–0.620.

No `[CHECK]` left: every number has a committed source (SASRec real and taste real on branch `muthur` 8d27e90a;
KuaiRand recent-first on `muthur` 6f43599f; fastest-wins in `phase2/policy/results/FASTEST.md` on main via #45).