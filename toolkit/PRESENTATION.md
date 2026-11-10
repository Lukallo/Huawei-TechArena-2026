# Finalist presentation: skeleton plus speaker notes (Phase 2)

**Facts (Final Agenda, SCENARIOS.md §0a):** top 6 announced Sun 16:30, talks 17:00–18:30. Round 4 (14:00–16:00)
overlaps prep, so **the deck must be complete before Round 4**. Plan for ~15 min of talk plus Q&A, **delivered by
Luka alone if needed.** Fill every `[SAT NIGHT]` slot from the logs on Saturday night; nothing is typed from memory.
Every number on a slide needs a source: a round log, a feedback file, or `ledger.jsonl`.
**Jury framing (field scan, 9 Nov):** Huawei values "efficient over sophisticated" and clear trade-off reasoning, so the
deck leads with the **baseline → gain ladder** (r0 → r1 → r2 → mask, each with its measured gain) and the **runtime budget**
(fresh-process seconds vs the limit), not the model zoo. "Top 6" vs "Top 8" finalists is unconfirmed: plan for either.

| # | Slide (≈1.5 min each) | Content | Fill from |
|---|---|---|---|
| 1 | The problem | "Which item should your agent offer?" One offer per listener, rival agents, 4 rounds with feedback. Our framing: a **choice under competition**, not plain click prediction | webinar slides 6 and 8 |
| 2 | What we learned in Phase 1 | Click model p(click \| history, item): top 15 of the field. What carried over: user taste from history, re-click behaviour, exposure bias | Phase 1 debrief |
| 3 | Our agent in one picture | candidates (recent, co-click, taste kNN, new items) → scorer (GBDT on GPU, optional SASRec blend) → competition-aware policy → anytime writer (a valid offer for every user within seconds) | `phase2/`, `venue/` |
| 4 | Round plan and why | R1 strong + ≤ 3 % exploration · R2 adapts to rivals · overnight learning from released responses (exposure-corrected) · R3 exploit · R4 frozen + small gated changes | SCENARIOS §0b |
| 5 | Results by round | Table: round, our share / accept rate, change made, gate result `[SAT NIGHT / SUN]` | round logs |
| 6 | Learning from feedback | What the released responses taught us: calibration (slate → single-offer probability), rival collisions, new items `[SAT NIGHT]` | overnight notebook |
| 7 | Efficiency | Fresh-process timing vs the limit, rows/s, model load. Every submission passed `check.sh` | `check.sh` logs |
| 8 | Validation discipline | Pre-registration, paired comparisons, select/confirm halves, and simulation over many worlds (worst case, not best case). Ideas tried vs kept | `ledger.jsonl`, sweep table |
| 9 | What didn't work | 2–3 honest negatives, e.g. the rival penalty against weak rivals, bf16 on the GPU | ledger, gpu_smoke |
| 10 | The field and next steps | SASRec (used), TIGER / HSTU (generative retrieval / sequence transducers: what we'd add with more time) | reading list |

**Speaker notes (one paragraph per slide; Luka reads them as written if alone):**
1. "The task was to pick one item per listener while other teams' agents offer theirs. So the question isn't only
   *will the user like it*, but *will they choose ours over the others*."
2. "In Phase 1 we built a click model that placed us in the top 15. It's the core of our scorer here: it reads a
   user's history and estimates how likely they are to take an item."
3. Walk left to right through the picture. Stress: "every submission writes a complete, valid answer within seconds,
   then improves it while time remains, so the time limit can't zero us."
4. "We didn't explore much in round 1: under competition, exploring costs choices. The real learning step was
   overnight, using the released responses, corrected for what each user was actually shown."
5. Read the table. Name one change per round and its measured effect.
6. One concrete lesson from the feedback, with its number.
7. "Efficiency was part of the brief, so every model was timed in a fresh process before we submitted it."
8. "We decided by testing in many simulated worlds and taking the policy that's robust across them, not the one
   that wins a single simulation."
9. Two negatives, with numbers: it shows the method.
10. "With more time: generative retrieval in the style of TIGER and HSTU, for the new items."

**Q&A prep:**
- *Why not one big neural model?* Under a time limit, a GBDT on a GPU with a fast fallback was safer. The sequence
  model was blended in only where it passed the gate.
- *How did you handle competition?* We simulated rivals, including copies of our own model, and measured how often
  our offers collided with theirs.
- *How do you know a gain is real?* Paired comparisons with a fixed split, decided before looking at results.
- *How did you use AI tools?* On laptops only, for code and analysis. People typed every VM command.
