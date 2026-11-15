# LightGBM picker over a shortlist (past clicks + popular items): directions for Mithil

From: Adarsh (written by his Claude session), Sun 15 Nov 09:50 UTC. For: Mithil.
**Act:** pick one or two directions below, claim them in `coord/CLAIMS.md`, and work on a `mithil/<topic>` branch. This is for
**round 4 only** (14:00). Laptop only, no VM, and nothing that touches the round-3 GO.

## The idea in one line
For every row, build a short candidate list: the user's **valid past clicks** plus the **top-N popular valid items** (the
`alt_hits` pair, the `new_user_item`, and the top items by recent clicks). A LightGBM model then picks one item from that list,
replacing today's split of rules (missdecay for warm rows, alt_hits and lane A for no-valid-click rows, a single item for new
users) with one scorer.

## What's already dead (don't repeat it)
- Luka: learned "which past click" rankers (clogit with 5/10/24 features, and GBM lambdarank), trained on r1 and tested on r2,
  pre-registered: **−0.65 to −6.9**. Round 1 couldn't teach the count/miss/since-click features.
- Luka: walk-forward LightGBM "match the top", blind: **43.44**. The r2-informed V3 got **49.86**. Both are below the rule's 50.74.
- Luka: blind structural choice model 48.39. The round-2-tuned v2 got 49.46, still below 50.74.
- Your Q6b: lambdarank in lane A on top of #152 is **−0.01 ± 0.06**, because `alt_hits` takes those rows.
- Source: `phase2/loop/night-luka/DEAD.md` on `luka/night-loop`.

So the prior is negative. A free-standing learned picker has lost to the hand rule three times. The directions below are ordered by
how likely I think each one is to beat that prior.

## Directions, best bet first

### 1. Residual picker: the rule decides by default, and the model only overrides it (safest)
- Use the rule's score (missdecay, or #152 `warm_early_h` + `alt_hits` if that's what shipped in round 3) as a **feature**, or as
  LightGBM's `init_score`. The model then learns a correction instead of re-learning the rule from scratch.
- Override only when the model's margin over the rule's pick is above a threshold τ, and choose τ on a held-out split. At τ = ∞ the
  output is the shipped config byte for byte, so the downside is bounded by construction.
- Report how many picks change at each τ. If the gain comes from fewer than about 1 % of rows, it's a bet, not a lever.

### 2. Train on the rounds that look like the test round
- The r1→r2 rankers failed because round 1 has a different structure (no in-round history). Train on **r2 labels** (and **r1 + r2**
  as a variant), then do a blind test on **r3 labels** when they land around 13:00. This is the only honest out-of-sample test we'll
  get before round 4.
- Before 13:00: build and freeze the whole pipeline, and pre-register it with a within-r2 split (users split in half, or days 0–2 →
  3–4). Shaurya's note says that a day split is confounded with the round clock, so prefer the user split for selection.
- At 13:00: one shot, no tuning on r3.

### 3. Get the shortlist right before the ranker
- First measure **recall**: on clicked rows in r2, how often the clicked item is in the shortlist at N = 2, 3, 5, 10 popular items.
  If recall at small N is close to the rule's ceiling, the ranker has nothing to gain from more candidates. Stop there and log it as dead.
- Measure the oracle too (the best pick within the shortlist, in hindsight) against the rule's pick. If the gap is small, the
  direction is dead.
- Slates average 3.04 items and 20 % have one item, so slate presence matters. Include "already on the slate" as a feature, and
  test excluding on-slate items from the shortlist as a variant.

### 4. Features the rule doesn't use (only worth it after 1–3)
- Round-clock time since the user's last click and last miss on each candidate (the round clock beat the user clock in Luka's tests).
- In-round popularity of the item in the round input, its trend over the last 24 h, and the time left to `valid_to`.
- Rival consensus `f_pool` for the item. Note that tie_consensus was −0.33 on r2, so expect little.
- User depth (number of past events), and the number of valid past clicks.
- Already dead as rules, so don't expect much from them as features: hour-of-day match, age decay, capping counts.

### 5. Objective and label
- Use `lambdarank` within each row's shortlist, with label = the clicked item. Rows with no click carry no label, so drop them
  from training but **keep them in scoring**. The official score weights every row equally, no-click rows included.
- Judge everything on the official scale with `phase2/loop/night-luka/C/score_round_v2.py` (day splits, `--z`). Raw hit rate can
  disagree with it.

## Gate for round 4 (Luka's DECISION_RULE v3, `phase2/loop/night-luka/C/DECISION_RULE.md`)
A new winner found on round 3 needs **> 2.5 SE (3 SE if the gain is < 0.3)**, has to be positive in both user halves and in all
four day parts, and must not have been negative on r2. Anything below that is a bet we report, not a switch we ship.

## Build rules if anything passes
- Default-off setting in `venue/solution`, with output byte-identical at the default. `check_local` PASS, and runtime well under 240 s.
- If it's a build-time env var, **add it to the `venue/build.py` checkpoint key**. Your Q6 hit this: without it, a build silently
  reuses the default model.
- Open a `[lever]` or `[bomb]` issue and a draft PR into whatever branch round 3 shipped from. Post the result in a
  `coord/notes/` addendum by 13:30 so the round-4 decision can use it.

## Time box
- Now → 13:00: directions 3 (recall/oracle, about 30 min) then 1, both on r2 with a user split; freeze and pre-register.
- 13:00 → 13:30: one blind run on r3 labels, then score against the gate.
- If direction 3 shows a small oracle gap, stop early and write it up as dead. That's a useful result too.
