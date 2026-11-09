# Huawei TechArena 2026: state for the Phase 2 lead (handoff, 2026-11-08)

Written by Marsellus (the Phase 1 coordinator) for the fresh Phase 2 session. A source is given for each fact.
Anything not verified is marked **UNVERIFIED** or listed under open questions.

## 1. Phase 1 outcome (verified)
- **Qualified for the top 15.** Source: Luka (chat, 2026-11-06) and the organisers' email (§2).
- **Counted public score: 0.832914 (#17 on public)**, with `box2_B_L22.csv`, md5 `f6d59085f8c8f7df8d2e9268e0619958`.
  - Source: `box/board_scores.tsv`.
  - Recipe: `box/final/MANIFEST_B_L22.md`; byte-rebuilt on box3 and box5.
- **Every upload on the final day**, as public score (change vs P5):

  | File | md5 | Public | Change vs P5 |
  |---|---|---|---|
  | P5 | c38dfb6f | 0.832783 | |
  | P9 | 1d6b0bf8 | 0.832744 | −0.000039 |
  | P10 | ba8dc2e5 | 0.832735 | −0.000048 |
  | RAY | 6e57e54a | 0.832820 | |
  | B+L22 | f6d59085 | 0.832914 | |
  | B+L22+C2 | f7b9d39c | 0.832913 | |

- **Staged but not known to be uploaded:** STACK-2 (`box4_STACK2.csv`, md5 `cb2200b1805642c6c133c4a6b44b5a8a`,
  box-candidates release; gated B + SRS10c@0.015; expected about 0.832934).
  - **UNVERIFIED:** whether Luka uploaded it. It isn't recorded in `box/board_scores.tsv`.
- **Debrief:** `box/DEBRIEF_2026-11-04.md`. Lessons (mistake → cost → rule): `Lukallo/ops lessons/2026-11-huawei-techarena.md`.

## 2. Phase 2 format and rules
**Source:** the organisers' email to Luka, pasted in chat on 2026-11-06 (Yelan Wang, Huawei Ireland Research Centre).
- **When:** 14–15 Nov 2026. Check-in 10:00 Irish time, 14 Nov.
- **Where:** Clayton Hotel Cardiff Lane, Grand Canal Suite, Level 1, Sir John Rogerson's Quay, Dublin D02 YT21.
- **Confirmation:** reply ACCEPT/DECLINE by **9 Nov 2026**, with attendance, the names of members not attending,
  and one contact person (name, role, email, phone, WhatsApp). Otherwise the place is forfeited.
  - **UNVERIFIED:** whether Luka has sent it.
- **Format:** four consecutive rounds. Teams develop, train and refine ML solutions on datasets provided on site.
  The challenge details, rules, submission guidelines and evaluation are revealed at the on-site introduction.
  Selected teams present to a technical jury, with Q&A.
- **Compute:**
  - A dedicated VM per team: H100, Ubuntu 24.04, CUDA 13.0, Python 3.12, PyTorch and TensorFlow environments
    with common data-science packages.
  - Package requests can be sent in advance; adding them during the event is slower.
  - All training must happen on the VM. Bring laptops and connect over SSH.
- **Submission:**
  - Model files plus inference code, run on NEW data in an isolated VM.
  - There is an inference time limit. Past it, execution is cut off and **only the predictions returned so far are scored**.
- **AI tools:**
  - Allowed on laptops: ChatGPT, Claude, and code or diagnostic generation.
  - **Autonomous agents must NOT operate on the VM.** No auto-SSH, no autonomous test running, no auto-fetching of logs.
  - VM command history is monitored.
- **Dress:** smart casual during the day; formal/business for the gala dinner on the evening of 15 Nov.
- **Hint from Phase 1 (second-hand, from another participant's public README; UNVERIFIED):** your agent offers
  items to a *simulated listener* in competition with other teams' agents, over ~4 develop→submit→evaluate
  rounds with executable submissions and a wall-clock limit with partial credit.
  The official challenge title: "Competing in the Intelligent Marketplace: Generative Sequential Recommendation Under Constraints".

## 3. Prepare before Saturday (no agents at the venue, so everything must run by hand)
1. **The ACCEPT reply plus package request**, before 9 Nov: lightgbm / xgboost / catboost (GPU builds), polars,
   pyarrow, implicit, faiss-gpu, optuna, numba, onnxruntime-gpu, RAPIDS if possible.
2. **A portable toolkit repo** (laptop → scp to the VM, run by a human):
   - a data loader;
   - a validation harness (select / confirm halves, bootstrap, paired control);
   - a fast GBDT pipeline;
   - a GPU slate-softmax / transformer template (the R60 / J26 recipe, `r5b_slatenet_expo.py`);
   - retrieval over the whole catalogue (FAISS);
   - **an anytime inference wrapper**: write predictions incrementally, cheapest model first, with a timer.
3. **One-page cheat sheets:**
   - the simulator facts (§4);
   - the gate rules;
   - the command recipes for each role;
   - the time-budget checklist.
4. **A timed rehearsal on the Phase 1 data** under venue rules: 4 rounds, humans typing every command, a strict
   inference limit. Measure the score lost per second of runtime.
5. **A presentation skeleton:** the approach, what we learned, the validation discipline.
6. **A local simulator** of a user choosing among offers, to rehearse a head-to-head marketplace round.

## 4. Phase 1 lessons that matter most for Phase 2
- **Transfer:** val-backed gains carried over ≈ 0.9; later-cut-only (d6) gains ≈ 0; within-event re-ranking ≈ 0.35.
  Gate on the metric that will actually be scored.
- **Blends beat single models by about +0.0015**, but a time limit may force a single fast model. Profile early.
- **Simulator facts** (Pumpkin's and tyler's measurements; `research_notes/2026-11-04_pumpkin_*`, MESSAGES 4 Nov):
  - users' tastes are isotropic (no archetypes);
  - a 1-click user's taste direction has cos ≈ 0.37 with their future clicks (0.46 at 2 clicks, 0.52 at 3);
  - the exposure sampler is roughly user-independent;
  - no-click slates carry ~1/15 of a click's information;
  - items are pinned by impressions;
  - the recommender's exposure taxonomy (user segment × NMF item group: L22 / SRS10c) was the only family that held on public.
- Pre-register, use paired controls and verify at the source. These matter more under time pressure.
- Budget for most ideas dying: ~4 of ~40 lanes were kept on 4 Nov.

## 5. Open questions for Luka
1. Has the ACCEPT reply gone out, with the contact person and attendees? Who is not attending?
2. Was STACK-2 (cb2200b1) uploaded, and what did it score?
3. Who attends from the 8? (Visible Phase 1 contributors: Luka, Adarsh, Nihal, Shaurya. Tanmai and ~3 others have no visible commits, possibly under other usernames.)
4. Which laptops are available, and does anyone have a GPU locally for rehearsal?
5. Should the Phase 2 lead run a rehearsal on hal / muthur before Saturday? (Agents are fine there; it's not the venue VM.)

## 6. Who does what (proposal; Luka confirms)
Roles are assigned by Luka and Adarsh after the Phase 2 brief has been read. Please don't put your own name in this table.

| Role | Proposed |
|---|---|
| Team lead / contact / final call | Luka |
| VM operators (the only people typing on the VM) | 2 people, TBD |
| Modelling: GBDT / features | TBD |
| Modelling: GPU nets | TBD |
| Validation / gate owner (nothing ships without them) | TBD |
| Inference packaging + time budget | TBD |
| AI-assistant drivers on laptops | TBD |
| Presenter (learns the whole pipeline) | TBD |
| Phase 2 coordinating agent (laptop / ops, never the VM) | the fresh Marsellus session |
