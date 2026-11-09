# Phase 2 scenario playbook (draft by zero, 9 Nov; owner: marsellus)

What we know (FACTS): one offer per listener against rival agents; the simulated user picks; 4 rounds with responses
released between rounds; all training on the VM; inference on new data in an isolated VM with a time limit, partial
predictions scored; Luka is the only typist; no agents on the VM. Everything else is unknown until the Challenge Introduction.
**Rule for the weekend:** never spend round time on something this page already decided.

## 0. Format and scoring: what we know vs what we infer (read before the Challenge Introduction)
**FACTS** (organisers' email + webinar `docs/huawei_opening_webinar.pdf`):
- Webinar title: *"Generative sequential recommendation under constraints"*. Slide 8: *"Improve quality **and efficiency**
  with each round"*. Email: inference has a time limit, and only predictions returned before the cut-off are scored.
- Slide 8: the same listener gets offers from **our agent, Agent A and Agent B**; the simulated user responds to the offers.
  *"Teams update their models between evaluation rounds."* Develop → submit (models collected) → evaluate (run on new
  data) → release responses → learn for the next round, ×4.
- Slides 2 and 4: events are typed (**played / skipped / replayed**), time matters (order, elapsed time, sessions), and
  the catalogue changes, **including new items**. Histories are long; the output is short (one item).
- Slide 5: a logged click reflects preference AND exposure; unshown items have unknown responses (Schnabel, IPS).
- Phase 1 click model p(click | H, i) is the stated building block.

**INFERENCES** (not confirmed; listen for each at the Challenge Introduction and tick it off):
| # | Hypothesis | If true, the strategy changes to… |
|---|---|---|
| H1 | Score per round = share of listeners who pick OUR offer (others' offers and "no choice" as alternatives) | Maximise P(win), not p(click): the competition-aware policy (default plan) |
| H2 | Agents A/B are **other teams' submissions** (we compete directly against finalists) | Expect strong, similar rivals: avoid the obvious top item where they'll collide; edges come from personalisation depth |
| H3 | Agents A/B are **fixed house baselines** (e.g. popularity, a simple model) | They're predictable: learn their offers from released responses after round 1 and best-respond |
| H4 | **Efficiency is scored** (runtime or a speed bonus), not just a cut-off | Prefer the smallest model within ~0.5% of the best; profile every ship |
| H5 | Later rounds weigh more, or only the final round counts | Round 1 = safe, strong baseline (no exploration by default, see §0b); keep the best for rounds 3–4 |
| H6 | Response = a typed event (play/skip/replay), not a binary click | Use skip as an explicit negative; train to P(play ∧ ¬skip) |
| H7 | Ties: two agents offering the same item split the win | Penalise items rivals are likely to offer (policy knob) |
| H8 | **User model** (Luka, 9 Nov). U1: soft choice with a no-click option. U2: hard threshold + argmax (takes the single best offer only if it clears a cut-off). U3: threshold + uniform pick among offers above the cut-off. U4: position bias | The round-1 diagnostic (`venue/run.sh diagnose`) tells them apart: a smooth calibration curve means U1, a step means U2/U3. Under U2 always offer our argmax (no 2nd-best or rival penalty); under U1/U3 the competition-aware knobs can pay |
| H9 | **Collision rule**: split / first responder wins / nobody wins / faster answer wins | Read it from the released rival offers (diagnostic). Nobody-wins or first-responder → avoid collisions harder. Faster-wins → efficiency becomes part of the score (H4) |
| H10 | **The simulator is itself a model** (the reading list hints at a generative sequential model) | The diagnostic scores which of our model families best predicts the simulator's actual picks. That family becomes the core: we model the simulator, not people |
| H11 | **Fatigue / novelty**: repeated offers decay, or new items get a boost | Recognise it: acceptance of re-offered items falls across rounds, or new items over-perform. Move: cap re-offers; raise `reserve_new` |
| H12 | **Feedback loop**: accepted offers enter the next round's history | Recognise it: next-round histories contain our accepted items. Move: add the future-value term (P(replay later)) for rounds 1–3 |
| H13 | **Item value weights / supply caps** ("sellers and creators", "under constraints") | Recognise it: weights or caps in the brief or the data. Move: weighted objective; per-item-cap solver (winston, `winston/ope-solver`) |
| H14 | **Adaptive rivals** (they retrain on released data) | Recognise it: rival offers shift toward round-1 winners. Move: level-1 anticipation (offer where rivals won't move next) |
| H15 | **Noise floor**: per-round score differences below about 2 SE (the diagnostic prints it) are noise | Never change the plan on a sub-2-SE difference |

**Questions for Luka to ask at the Challenge Introduction** (each answer picks a row above): the exact score per round and
how rounds combine; who Agents A/B are; how ties and "no choice" are scored; whether runtime counts beyond the cut-off;
what the released responses contain (rivals' offers? event types? positions?); how the user chooses (a threshold, or a probability that rises with fit?), whether offer order matters, how collisions are settled; whether the inference VM has a GPU; the time limit and whether model loading counts.

## 0a. The schedule (FACT: organisers' Final Agenda, dated 2026-11-05; times Irish = UTC)
| When | What | What we do |
|---|---|---|
| Sat 10:40–11:10 | Challenge Introduction + Q&A | Luka asks the §0 questions **plus: can we SSH to the VM over lunch, the breaks and overnight? Do jobs keep running?** |
| Sat 11:10–11:30 | **Laptop setup: 20 min only** | `git clone` + `bash venue/bootstrap.sh` + `bash venue/profile.sh DATA`. Must take <10 min (timed on Fri) |
| Sat 11:30–13:00 | Round 1, part 1 (90 min) | R0 → valid submission by ~12:00; then R2. **Before lunch, start the long training in tmux** |
| Sat 13:00–14:00 | Lunch | The GPU keeps training (if allowed): ~1 h free compute |
| Sat 14:00–15:30 | Round 1, part 2 (90 min) | Gate + ship R2 + policy. Freeze 15:00 |
| Sat 16:00–19:00 | Round 2 (3 h) | Round 1 responses (if released by then): rival model + IPS update. Freeze 18:30 |
| **Sat 19:00 → Sun 10:00** | Dinner + **overnight (15 h)** | Biggest window. On the laptop with AI: analyse round 2 responses, write round 3 code. If the VM stays reachable and jobs keep running: the big overnight training (SASRec / blends / HPO) |
| Sun 10:00–13:00 | Round 3 (3 h) | Ship the best gated blend. Freeze 12:30 |
| Sun 14:00–16:00 | **Round 4 (2 h) AND presentation prep, at the same time** | Round 4 = round 3's model + only small gated changes (Luka is also on slides). Freeze 15:30 |
| Sun 16:30 | **Top 6 announced** → 17:00–18:30 finalist presentations (~15 min each) | Only 30 min between the announcement and the talks: **the deck must be finished before round 4** |

Consequences:
- **Prize = top 6 by score, then the jury.** The presentation is only for the top 6, so score comes first. But the deck is
  built from Friday onwards and filled with results on Saturday night, not Sunday afternoon.
- **Breaks are compute.** Every round boundary and meal break is a chance to run long jobs, if the VM allows it. Ask on Saturday morning.
- **The 20-min setup slot is tight.** If bootstrap fails, Plan B (scp tarball + wheelhouse) starts at 11:20, not later.
- **Field scan (zero, ops `projects/huawei/2026-11-09_field-scan.md` @ ec2d473; public sources):** the 2025 final winners
  switched CPU → GPU *during* the final, so keep the GPU rung (CatBoost/XGBoost GPU) ready, not just documented. Huawei says
  it values "efficient over sophisticated": a strong baseline, then measured iteration, tested assumptions, clear trade-offs.
  The 2024 jury praised clear communication. 2022's Irish edition was also a recommender task (ads CTR, AUC + GAUC).
  **Unconfirmed:** the public page says "Top 8" before the talks; the organiser email says top 6 (asked in Luka's rules email).

## 0b. Round plan (default; adjust once the scoring is known). Revised 9 Nov after the red-team review
| Round | Aim | Ship |
|---|---|---|
| 1 | **Strong AND valid.** Under competition, exploration is expensive (users who get a worse offer pick the rival), and our sim shows the model's biggest lead is in round 1 | Best ready rung + `laneA_mask`, **ε = 0 by default**. A valid submission early, then upgrade. Exploration (ε ≤ 3 %, logged propensities) only if the request count is large enough for OPE (n·ε ≳ 1500, i.e. ≳ 50k requests at 3 %) |
| 2 | **Assume NO round 1 feedback yet** (R1 ends 15:30, R2 starts 16:00) | If the responses arrive: calibrate + rival model. If not: the "no-feedback" path (same model, more training data/time; ε = 0 unless the same n·ε ≳ 1500 rule holds) |
| night | Analyse rounds 1–2 responses on the laptop | Calibration, rival model, SNIPS/DR estimates of the candidate policies, round 3 code |
| 3 | Exploit | Best gated blend + the policy chosen from the overnight analysis; ε = 0 |
| 4 | Final: no risk (Luka is also on slides) | Round 3 model + small gated changes only; freeze 30 min before; fresh-process timed dry run |

## 1. Model ladder (always submit the highest rung that is READY; climb between rounds, never mid-round)
| Rung | Model | Build time on site | When it's the strongest |
|---|---|---|---|
| R0 | Popularity (recent window), per segment if any | 5 min | Cold users, a broken pipeline, a safety net. Stage 0 of every `anytime` ship |
| R1 | Personal: re-offer the user's top recent item + co-click neighbours | 15 min | Short histories; strong repeat behaviour |
| R2 | **LightGBM offer scorer** on candidates (Phase 1 feature families: recency, counts, co-click, user×item-group exposure taxonomy) | 45 min | **Default core.** Our Phase 1 workhorse (0.83 AUC lineage). Robust, fast, CPU-safe |
| R3 | + SASRec score as a feature / blend member | +30 min | Long ordered histories, strong sequential patterns. **9 Nov: blend FAILED its gate on synthetic data (PR #43). Not in the default ladder until it passes on real sequence data** |
| R4 | + MNL choice model (slatenet) for P(choose ours \| the set offered) | +30 min | Once round 1 responses show the user choosing between offers (always, by the format) |
| Policy | **DEFAULT `laneA_mask`** (market-v3 sweep, 9 Nov, PR #47): offer R2's best item, minus items this user already rejected or skipped from us | ready-made | **Every round.** Best median and near-best worst case across 23 simulated worlds. Masking beats plain R2 against copies of our own model on 6/6 seeds |
| Switch rules | (1) identical offers earn **nobody** anything, or rivals offer our best item to ≥90 % of users → `laneA_mnlclone` (2nd/3rd item if uncontested) or a different model; (2) the **fastest** answer wins ties → stay on `mask` (it beat re-offer and popularity vs bots); `r1 --fast` only if we also collide on ≥ 50 % of requests (clones); **never** pure popularity (0.06–0.10 vs 0.41–0.62; winston, PR #45); (3) the **rules** say a pick earns the item's value → maximise value × p; (4) **never** add the future-value bonus (it lost −0.03 to −0.17) | — | Decided by hand from the Challenge Introduction answers; the round-1 diagnostic is advisory only (prints CANDIDATE lines, never switches) |
| Learner | Stateless IPS learner + ε in rounds 1–2 | 20 min | **Optional, not default:** at ~1000 requests per round it never beat `laneA_mask` (median −0.001 to −0.003; pre-registered check). Use it only if the request count is far larger |

Blends beat heroes (Phase 1: blend +0.0015, a hero model −0.0022). Ship rank-averaged blends of rungs that pass the gate.

## 2. Situations and first moves
| # | Situation (how we recognise it) | First move | Then |
|---|---|---|---|
| S1 | **As expected:** one offer per user vs rivals, metric = share of choices won | R0 in 10 min → R2 + policy for round 1 | Round 2: fit rival behaviour from the released responses; tune the policy knob |
| S2 | **Rival offers are revealed** in the responses | Model each rival directly (which items, how predictable) | Policy targets the items rivals rarely offer; plan to win the contested users only where our p is clearly higher |
| S3 | **Rivals are other teams' agents**, not fixed bots | Assume they're near-argmax of a good scorer (they read the same papers) | Differentiate: the 2nd–3rd best item per user is often the winning one. Check in round 2 data |
| S4 | **Slate (top-k) instead of a single offer** | Policy → top-k by expected wins; MNL handles the set | Diversity penalty within the slate |
| S5 | **Plain click/AUC prediction** (Phase 1-like) | R2 directly, Phase 1 recipe | Blend R2 + R3 |
| S6 | **Real-world-like data** ("listener" → music/streaming: skips, play time, artist/genre) | `python -m toolkit.load DATA` profile; map to (user, item, time, response); metadata = item-group features | Item metadata replaces the Phase 1 taxonomy features; SASRec helps more on sessions |
| S7 | **Many cold users/items** in the new data | Popularity by segment + metadata kNN | Weight R0 higher for users with <3 events. **If the whole history spans ≤3 days at normal density, R2 is near chance (AUC 0.50–0.57, scorer-v2 test): ship R1 (re-offer recent + co-click), not R2.** Thin histories (median < 10 events/user) are ambiguous: real KuaiRand (6.5/user, leak-fixed) favoured recent-first by ~0.04 share (muthur B2), but our synthetic data (median 8) favours lane A. So stay on `mask` and compare R1 vs mask on the round-1 responses. `profile.sh` prints WARN (span) / NOTE (thin) |
| S8 | **Data too big for RAM / slow** | polars lazy + sample users for development; train on full only at the end | GPU GBDT if the smoke test says it's ≥2× faster |
| S9 | **Very tight time limit**, or model loading counts | Ship order: R0 for everyone first, then upgrade users in order (anytime) | Smaller bag; precompute nothing heavy at load; CPU-safe path |
| S10 | **Inference VM has no GPU** | Every shipped model must predict on CPU in time (tested Fri) | Never ship a GPU-only path |
| S11 | **Packages missing** on the VM | Wheelhouse on the laptop; numpy-only fallback in `anytime` | Ask the organisers once, don't wait |
| S12 | **Label leak** (several events per user; later histories reveal earlier labels) | Don't build on it; tell Luka | Luka decides whether to raise it; fix our own validation split |
| S13 | **A round goes badly** (score below baseline) | Resubmit the last good rung next round; don't chase | Audit the pipeline (format, id mapping, row order) before any model change |
| S14 | **Luka tired / time short** | Freeze 30 min before each deadline; the copy-paste blocks only | No new ideas after the freeze |
| S15 | **Typed events** (play / skip / replay / duration) | Map events to response: replay > play > skip; skip = explicit negative | Event-type features in R2; SASRec event-type embedding (already supported) |
| S16 | **New items** appear in the evaluation data | Item cold-start: metadata / popularity-in-window features, never only item-id embeddings | Reserve a share of offers for new items if the responses show users like them |
| S17 | **Efficiency is scored** | Profile every rung; ship the smallest within ~0.5% of the best | Keep a "fast" variant of each rung |

## 3. What must exist by Fri 18:00 UTC (each tested by a script that types the cheat-sheet commands)
1. **One command per rung** (R0–R4, policy, learner), each taking the profiled data and writing a valid submission.
2. **Adapters** for the likely data shapes: Phase 1 format, (user, item, time, response) logs, and logs with item metadata.
   Tested on Phase 1 synthetic data + 2–3 public datasets of different shape (lane C sweep).
3. **CPU timing table:** each rung's train and predict time at 1×, 3× and 10× Phase 1 size → decides what fits in a round.
4. **Policy defaults from the scenario sweep** (the worst-case-robust knob), plus "if round 1 looks like X, switch to Y" rules.
5. **The cheat sheet for one typist:** per rung, one paste block; per situation, the first command.
6. **Presentation skeleton** (jury Q&A): problem, approach, the competition-aware policy, round-by-round learning, results
   table to fill in on Sunday; one slide on SASRec/TIGER/HSTU and why we chose what we did.
7. **Laptop kit:** repo + wheelhouse + cheat sheet offline on Luka's laptop, SSH key set up, charger.
