# Phase 2 scenario playbook (draft by zero, 9 Nov; owner: marsellus)

What we know (FACTS): one offer per listener against rival agents; the simulated user picks; 4 rounds with responses
released between rounds; all training on the VM; inference on new data in an isolated VM with a time limit, partial
predictions scored; Luka is the only typist; no agents on the VM. Everything else is unknown until the Challenge Introduction.
**Rule for the weekend:** never spend round time on something this page already decided.

## 1. Model ladder (always submit the highest rung that is READY; climb between rounds, never mid-round)
| Rung | Model | Build time on site | When it's the strongest |
|---|---|---|---|
| R0 | Popularity (recent window), per segment if any | 5 min | Cold users, a broken pipeline, a safety net. Stage 0 of every `anytime` ship |
| R1 | Personal: re-offer the user's top recent item + co-click neighbours | 15 min | Short histories; strong repeat behaviour |
| R2 | **LightGBM offer scorer** on candidates (Phase 1 feature families: recency, counts, co-click, user×item-group exposure taxonomy) | 45 min | **Default core.** Our Phase 1 workhorse (0.83 AUC lineage). Robust, fast, CPU-safe |
| R3 | + SASRec score as a feature / blend member | +30 min | Long ordered histories, strong sequential patterns |
| R4 | + MNL choice model (slatenet) for P(choose ours \| the set offered) | +30 min | Once round 1 responses show the user choosing between offers (always, by the format) |
| Policy | **Competition-aware choice:** maximise P(user picks OUR item \| likely rival offers), not raw p(click) | 15 min, ready-made | **Every round.** Rivals pile onto popular / top-scored items, so one less-contested good item can beat the obvious one |
| Learner | IPS-corrected update from released responses + ε exploration in rounds 1–2 | 20 min | Rounds 2–4 |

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
| S7 | **Many cold users/items** in the new data | Popularity by segment + metadata kNN | Weight R0 higher for users with <3 events |
| S8 | **Data too big for RAM / slow** | polars lazy + sample users for development; train on full only at the end | GPU GBDT if the smoke test says it's ≥2× faster |
| S9 | **Very tight time limit**, or model loading counts | Ship order: R0 for everyone first, then upgrade users in order (anytime) | Smaller bag; precompute nothing heavy at load; CPU-safe path |
| S10 | **Inference VM has no GPU** | Every shipped model must predict on CPU in time (tested Fri) | Never ship a GPU-only path |
| S11 | **Packages missing** on the VM | Wheelhouse on the laptop; numpy-only fallback in `anytime` | Ask the organisers once, don't wait |
| S12 | **Label leak** (several events per user; later histories reveal earlier labels) | Don't build on it; tell Luka | Luka decides whether to raise it; fix our own validation split |
| S13 | **A round goes badly** (score below baseline) | Resubmit the last good rung next round; don't chase | Audit the pipeline (format, id mapping, row order) before any model change |
| S14 | **Luka tired / time short** | Freeze 30 min before each deadline; the copy-paste blocks only | No new ideas after the freeze |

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
