# Every decision so far, and why (for Adarsh, Anish and Shaurya, the presenters)

Written 14 Nov 2026 by Adarsh's Claude agent, from the repo. Every point says where the evidence is, so you can
check it or quote it. Read sections 1–3 before Round 1, and the rest before Sunday.

**Warning: the deck (`toolkit/PRESENTATION.md`) is out of date.** It was written on 10 Nov, before the real format
arrived on 13 Nov. Slides 3, 4, 7 and 8 still describe the `mask` policy, ~1,000 requests a round and a 60 s check.
All three are wrong now (see D1, D6 and D7). Fix the deck before you rehearse.

---

## 1. The task in five lines
- Every team offers one item per row (a user at a time). All teams' items form one pooled slate, and the user picks one
  item or nothing.
- **Score per row = P(our item is chosen | the user clicks something on the pooled slate).** If several teams offer the
  same item, every one of them gets full credit. A missing row, or an item outside its validity window, scores 0.
- About 75,000 rows a round. We submit `model.zip`, and it runs once after the deadline: 240 s, **model load included**,
  no network. Our latest submission is the one that counts.
- 4 rounds, **the total is the average**. After each round, everyone's slates and clicks are released as training data.
  The feedback has **no team column**, so we can't see who offered what.
- A duplicate rowid or an item that isn't in the catalogue stops the run. Everything yielded before that still counts.

Sources: `coord/notes/2026-11-13_tanmai-to-team_phase2-emails-and-docs.md`,
`coord/notes/2026-11-14_adarsh-to-team_organiser-answers.md`.

## 2. What we submit (venue-v2), in one picture
```
catalogue + rows ──► safe answer for every row at once (most popular item valid at that time)
feedback ──► each user's past clicks ──► ~60 candidates ──► LightGBM p(click) ──► best VALID item
                                                                          │
                                          guard: never a repeated row, never an unknown or expired item
                                                                          ▼
                                 yield in batches; if the model is late or slow, the safe answer fills the gaps
```
Code: `venue/solution/solution.py` (inference), `venue/solution/build_zip.sh` (build), `phase2/offer/offer.py` (model).

## 3. The decisions

### D1. Policy: offer our single best item, ignoring the rivals ("plain greedy lane A")
- **Why:** under full credit, copying a rival costs us nothing. Our earlier default, `mask` (skip items the user
  already turned down from us), moved us off items that stayed in the slate anyway, and it lost badly when rivals
  were copies of us (−0.04, and −0.09 against a twin). A smarter mask (`maskx`) needs to know who offered what, and
  the feedback doesn't say.
- **Evidence:** 12 simulated worlds, a pre-registered rule, select/confirm seeds. Lane A was the only policy never
  more than 2 SE below the best. `phase2/market/ROUNDS.md` §C3 (PR #60, branch `marsellus/fullcredit`).
- **A side finding worth knowing:** copying a predictable strong rival can *raise* our share, because a duplicate
  shrinks the pooled slate. It was seen in the simulator against bots only and never tested as a policy.

### D2. Model: candidates, then a gradient-boosted tree (LightGBM) on 15 features
- **Candidates:** the last 10 clicks, co-clicked items, items close to the user's taste, and the popular items valid
  now.
- **Features:** taste match (5), repeat (2), user activity (2), co-click strength (2), item popularity and CTR (4).
- **Why:**
  - It's fast and runs on CPU.
  - It beat raw taste matching (+0.019 / +0.007 chosen rate).
  - It beat "re-offer the last click" (0.59 vs 0.40, synthetic).
- **Evidence:** `phase2/offer/README.md` "v1 design" and "v1 record".

### D3. LightGBM on CPU, not CatBoost on GPU (yet)
- **Why:**
  - LightGBM was wired in first and is fast enough: ~30 s to train at 1M rows on CPU.
  - The PyPI LightGBM has no CUDA. CatBoost on the GPU is faster and slightly better (7M × 300 in 27 s on Luka's
    rented H100), but nobody has wired it into the build yet.
- **Status:** a to-do, Lukallo/Huawei-TechArena-2026#66. Evidence: `toolkit/gpu_smoke/RESULTS.md`.

### D4. Plain SVD taste vectors (12 dimensions); no fine-tuning, no 8-dim sphere (yet)
- **Why:**
  - Tested on 9 Nov on a small synthetic world (3k users, 2k items). There the Phase 1 SVD settings lost slightly
    (0.754 vs 0.761), and slate-softmax fine-tuning overfit.
  - Centring + top-8 PCA (the sphere, our biggest Phase 1 win) was never tested.
- **Why that test is weak:** the world was ~25× smaller than Phase 1. The true vectors scored 0.806 vs our 0.761, so
  vector quality is the gap.
- **Status:** porting the Phase 1 recipe on the real data is the top modelling to-do (#66).
- **Evidence:** `phase2/offer/README.md` "v1 design"; Phase 1 results in `phase1/README.md`.

### D5. The sequence model (SASRec) is out
- **Why:**
  - On synthetic data, blending it in helped less than our noise bar.
  - On real public data it passed in only 1 of 3 worlds, where we required 2 of 3.
  - In Phase 1 the sequence-only AUC was 0.53, close to random: the click is the best match for taste out of a fixed
    slate, not a "what comes next" sequence.
- **Evidence:** PR #43, `phase2/sasrec/`.

### D6. No exploration (we never offer worse items to learn)
- **Why:** with ~1,000 requests a round (our assumption before 13 Nov), choosing an option by its estimated value
  found the true best one only 36–46 % of the time, vs 71 % for keeping the default. Rounds are averaged, so a weak
  round costs as much as any other.
- **Revisit?** The real rounds have ~75,000 rows, so exploration is cheaper than we assumed. But all teams' clicks are
  released anyway, so we learn from everyone's offers without exploring ourselves.
- **Evidence:** `phase2/policy/results/OPE_n1000.md` (PR #45), `toolkit/SCENARIOS.md` §0b.

### D7. Built for the clock: the safe answer first, the model in the background
- At import it reads the catalogue and the rows and works out the safe answer (the most popular valid item) for every
  row. The model loads in a background thread.
- If the model isn't ready by 60 s, safe batches start going out. Model work stops at 180 s (240 s limit, with a
  margin), and any row left gets the safe answer.
- **Why:**
  - Model load counts inside the 240 s.
  - Anything yielded before a timeout or crash still scores, so the worst case is "popular items", never 0.
- **Speed:** model load ≤ 0.03 s and prediction takes seconds (H100 test). The real number to record is
  `check_local` on round 1's 75k rows.
- **Evidence:** `venue/solution/solution.py` docstring and `SETTINGS`.

### D8. The guard on every output
- No rowid twice, only catalogue items, and only items valid at the row's time (unless nothing is valid then).
- **Why:** a duplicate or an unknown item stops the run, and an expired item scores 0.
- **Evidence:** `solution.py` `Guard`; 23 tests in `venue/solution/test_solution.py`; 3 independent reviews.

### D9. IDs output as the exact text from the CSV (strings)
- **Why:** the organisers' README says both values are strings.
- **What to check:** check it on round 1. The switch is `ID_OUTPUT` / `ROWID_OUTPUT` at the top of `solution.py`.

### D10. Nothing installed or vendored; the model trained with the scoring image's own Python
- **Why:**
  - The scoring box has only the listed packages. A `pip install` passes `check-submission` but fails scoring, and the
    round scores 0.
  - Training with the same LightGBM version that loads the model avoids version mismatches.
  - Native model files only (LightGBM text, arrays in `.npz`), no pickles.
- **Evidence:** `build_zip.sh` header; readiness item C2.

### D11. How we decide anything ("validation discipline")
- **The method:**
  - Write the pass rule down and commit it before running (`phase2/offer/gates/ledger.jsonl`).
  - Compare paired versions on the same users, and require a win on both halves (select and confirm).
  - Compare against a **shuffled-column control**, bootstrapping over model refits, not just over users.
  - Judge on the decision metric (the chosen share), not AUC: two feature groups passed on AUC and failed on choices.
  - Automatic switches proved wrong in 5 reviews in a row, so a person decides.
- **At the venue:**
  - A change smaller than 2 SE between rounds is noise.
  - One change per round.
  - Freeze 30 min before each deadline.
  - If something isn't valid in time, ship the previous version.
- **Evidence:** `phase2/offer/README.md` §4 and §6, PR #51, `toolkit/CHEATSHEET.md`.

### D12. What we tried and dropped (all pre-registered)
| Idea | Result |
|---|---|
| Audience-view scorer for new items (idea credited to ATU's public write-up) | passed formally, but a shuffled control did as well → dropped (PR #51) |
| Three taste variants (all clicks, seed-averaged SVD, whole-history repeat) | all failed (PR #53) |
| SASRec blend | 1 of 3 real worlds → out (PR #43) |
| Recent-first fallback | lost on synthetic data, but won by ~0.04 on real KuaiRand → kept only as an idea for short histories |
| "If the fastest answer wins ties, ship popularity" | popularity 0.06–0.10 vs 0.41–0.62 → rule dropped |
| Choice-target retune (Vincent) | killed (draft PR #61) |

### D13. Rules of the event (14 Nov answers)
- Data may leave the VM; we commit round files to `venue_data/`.
- Off-site compute is allowed, but the VM is stronger. Remote teammates may not help.
- Phase 1 data and our pre-written code are allowed.
- Rounds are averaged, and model load counts inside the 240 s.
- No AI agent ever operates on the VM: people type every command there. Luka submits.
- Source: `coord/notes/2026-11-14_adarsh-to-team_organiser-answers.md`.

## 4. Phase 1 in one minute (the jury will ask what we carried over)
- Top 15, with counted public AUC 0.832914.
- **Climb on the public leaderboard:**
  1. SVD taste + LightGBM: 0.744 → 0.798.
  2. Fine-tuned vectors: 0.814.
  3. Skip-aware (Rocchio) taste: 0.816.
  4. **8-dim sphere projection: 0.8205** (the biggest single step).
  5. Bayesian user estimates: 0.823–0.824.
  6. Blends: 0.825.
- **Findings about the simulator:**
  - Taste is a unit vector in 8 dimensions.
  - Taste doesn't drift during the week.
  - Skipped items carry taste.
  - Re-clicks get a bonus.
  - Late in Phase 1 we found an exposure channel: which items a user tends to be shown.
- **Carried into Phase 2:** the idea (taste from history + repeat bonus + a click model), the validation method, and
  the tooling. The full Phase 1 recipe isn't in the shipped model yet (D4). Porting it is the plan for rounds 2–4.
- **Evidence:** `phase1/README.md`, `phase1/box/DEBRIEF_2026-11-04.md`.

## 5. Questions the jury will probably ask
- **Why so simple?** "Efficient over sophisticated" is what Huawei asked for. A tree model with a safe fallback can't
  score 0 on the clock, and it retrains in about a minute between rounds.
- **How did you handle rivals?** Full credit means we don't need to avoid them, and our simulator showed avoiding them
  hurts against copies of us (D1).
- **How do you know a change helped?** D11: pre-registered, paired, shuffled control, one change per round, 2 SE bar.
- **How did you use AI?** On laptops only, for code, review and analysis. People typed every VM command.
- **What would you do with more time?** The full Phase 1 sphere recipe on the real data, exposure features, and
  better cold-start users, which are where every model is weakest.
