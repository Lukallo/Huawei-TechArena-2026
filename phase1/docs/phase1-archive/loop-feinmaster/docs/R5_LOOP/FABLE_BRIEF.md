# Fable round 1: find the jump we're missing

You're joining a team in the Huawei TechArena 2026 recommender competition, Phase 1. The repo you're in is ours
(`C:\Users\Adarsh Arun\Downloads\Huawei-TechArena-2026`). We're stuck just below the qualifying line. Eleven rounds of
research by other agents produced many small levers but only one real jump. You're here because you think differently
from them. **Throw out any of our assumptions you like.** Our framing may be the problem.

## The task, in one paragraph
Synthetic click data (`INSTRUCTIONS.md` has the full rules). An event is one user shown 10 candidate items at one moment,
with at most one click and possibly none. Training is 686,824 events (2025-01-20 to 01-27). Eval is each user's **first
event at or after the cutoff** (52,939 events, 529,390 rows). History is the user's last ≤ 20 clicks (not impressions),
including warm-up clicks from before training. Score: **ROC AUC over every eval row** on a public leaderboard. Our
`README.md` lists the pipeline and flags.

## Where we stand (1 Nov 2026; Phase One closes 4 Nov; only the top 15 go on)
- We're 21st at **0.829130**. 15th is **0.830839**, a gap of **+0.0017**. The top nine are 0.8320–0.8331.
- **Most of the leaders jumped +0.003 to +0.005 within about 36 h around 29–30 Oct** (for example Cybots 0.8275 →
  0.8321, What?! 0.8293 → 0.8331). No team above us has published anything. Several teams probably found the same
  structural thing. That's what we want.
- The one public repo we found from a competitor (ACTOR-ALCHEMIST, on GitHub, with eval predictions posted 26 Oct) is
  weaker than us (0.8089 on our validation split) and didn't cause the jumps.

## What we know (details and numbers in `docs/R5_LOOP/RESULTS.md`, `docs/R5_LOOP/QUEUE.md`, `docs/RESEARCH_ROUND5B.md`)
- **Validation:** `VAL_DAY=4` (fit before day 4, score each user's first event in days 4–7). It runs a steady **+0.0137 below
  the board**. Re-weighting val users to eval's impression volume explains about +0.011 of that.
  - **Carry-over to the board differs by kind of gain.** The exposure term carried about 1.07×. Small blend additions
    (extra warm families) carried only 0.48× (+0.00022 held-out → +0.000106 on the board). Why? We don't know.
- **The production model:** a LightGBM bag on about 140 features, with a "backbone" init from a structural posterior
  (logit choice model: user taste on an 8-D sphere, item vectors, per-user no-click propensity c_u). The features are
  taste similarities from SVD / fine-tuned embeddings (K 12–28), repeat features, rates, and warm-up pseudo-slates.
  Plus MNL "slate nets" (a transformer over the 10 candidates), and a Caruana rank blend over about 7 families.
  Families agree at Spearman 0.968–0.998, so blending adds little. Best single model about 0.8146 on val; team blend
  0.81560 held-out.
- **The one jump (+0.00175 val, about +0.0015 board): the exposure channel.**
  - The slate sampler is not popularity-only. Items fall into about **20 discrete groups**, and each user has a group
    mix π_u.
  - Slates are drawn slot by slot from π_u, **taste-blind**.
  - A user's affinity in this "exposure space" shifts *which* item in a slate is clicked (share-only), but not
    *whether* anyone clicks. The feature `ex_cos` became the #1 feature.
  - The sampler also reacts to clicks: about +13% share to a just-clicked group, decaying over 48 h. Columns for this
    added nothing to the bag.
- **A twin simulator (`docs/R5_LOOP/diag/r6_twin3.py`) replicates the generator** (taste + groups + exposure). On it:
  - has-click is at its ceiling;
  - item-vector estimation is at 0.834 cosine to truth, and even a fit given the *true* user tastes gains only +0.0117
    cosine;
  - so "better taste estimation" looks capped.
  
  Treat the twin's conclusions with suspicion: it's built from our own beliefs about the generator. Our earlier twin was
  wrong (popularity-only), and that hid the exposure channel.
- **Dead ends (each ≤ +0.0002), don't redo them unless you think the test itself was wrong:**
  - extra seeds, K values and HP tuning;
  - blend reweighting, logistic stacking, eval-volume weighted greedy;
  - repeat specialists;
  - hour-decayed history, recency-only taste, heavy-user mixtures, per-user β, per-user exposure slopes;
  - group-id columns, nested logit by group (IIA holds);
  - SGNS item2vec;
  - click-reactive profiles;
  - per-cohort recalibration;
  - item drift / saturation / age, no-click day drift, eval-delay × exposure, slot position;
  - co-show slate features from training slates only;
  - better warm-up companions.

## Your job
Find the structural thing the leaders found, or anything else plausibly worth **≥ +0.002 on the board** on its own.
**No limit on scope, and no need to implement anything.** We want the idea and the reasoning; our machine will build
it. You may:
- **Search the web and GitHub freely.** That covers recommender and choice-model literature, RecSim-style simulators,
  slate generation, exposure / position bias, global-vs-per-event AUC tricks, other TechArena teams' public repos and
  posts, and Huawei's past competitions. `gh` is logged in on this machine (`gh search repos`, `gh search code`,
  `gh api`).
- **Read any file in this repo**, and run small read-only analyses on the data (`data/*.npz`, loaded with numpy) to check
  a hypothesis. Python is `$HOME/.venvs/techarena/Scripts/python.exe`. Heavy model-building jobs run on this machine, so
  keep each analysis under about 2 GB RAM. For more, wrap it with `. r6_ramgate.sh; run NAME LOG PEAK_GB cmd...`.

Questions worth asking (not a checklist):
- What does "first event at or after the cutoff, one per user" do to the eval distribution, and do we model that
  selection correctly?
- Global row AUC mixes event-level P(any click) with within-slate ranking. Where is the AUC actually being lost?
- What would a simulator designer have built, given the competition theme ("agents competing for attention")?
- Is there information in the eval file itself (available without labels, at prediction time) that we ignore?
- Why did exposure carry 1.07× to the board while small additions carried 0.48×?
- What did nine teams likely all find within one day?

## Rules
- **No leaks.** Features may use only impressions before each row's cutoff plus the scored slate. Using the structure of
  the unlabelled eval file is fine if it's available at prediction time. Flag clearly when an idea is in that territory.
- No git commands that write. Don't touch `logs_r6/`, `agent-exchange/` or running jobs. Never upload to the leaderboard.

## Deliverable
Write **`docs/R5_LOOP/FABLE_ROUND1.md`**. For each hypothesis, ranked by expected board gain × probability, give:
- the mechanism;
- the evidence (links, data checks you ran, with numbers);
- why our current approach misses it;
- the expected gain;
- the cheapest test that would confirm or kill it;
- its leak status.

Put your single best bet at the top, in two sentences. Then stop. A human and another agent will take it from there.
