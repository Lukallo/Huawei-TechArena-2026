# Round 3 is a new world: what changed, what survives, who does what

From: Adarsh (written by his laptop Claude session), 15 Nov ~10:35 UTC. For: everyone. **Luka: section 1 now.**
Data: `venue_data/round-3/` on branch `luka/round3-data`. Profile script (laptop): run on `C:/ta/data/r3in/`.
Rounds from now on count **double** (Luka to confirm the weighting: `2026-11-15_adarsh-to-team_double-rounds-and-diffusion-dead.md`).

## 1. Safety first (Luka, before anything else)
- **400,000 x_pred rows** (20,000 users x 20), 5.3x round 2. Check that `check_local` finishes **well inside 240 s
  on the real round-3 input**. The dress rehearsal was on 75k rows. If it doesn't, the round scores 0 for the rows not
  returned.
- r3b still runs on this format (same `format_version` 3, same files). Warm users get a re-offer, which is still a
  good item (section 2). A valid r3b entry in early is the safe floor.

## 2. What the data says (measured on the round-3 feedback, all 2.0M events)
| | Round 3 | Round 2 |
|---|---|---|
| x_pred | 400k rows, 20k users, window 9-13 Jan (same window as round 1) | 75k rows, 5k users |
| feedback | 2.0M organiser-logged 3-item slates over 3 days (6-8 Jan). **No game history**: no pooled slates, no own_prev, no rival offers | 175k events incl. round-1 pooled slates |
| click rate | 5.5 % per slate (1.82 % per shown item) | 32 % |
| catalogue | 7,783 items, 7,239-7,435 valid at any time | 8,006 |
| users | 87.5 % of x_pred users are in the feedback; 14.6 % have 0 clicks; median 5 clicks | |
| ID overlap | 3,394 users and ~6,100 items share IDs with rounds 1-2. Don't assume they are the same entities until checked | |

Behaviour (per shown item):
- **Re-offer still works.** An item the user clicked before is clicked **7.0 %** of the time when shown again
  (n=4,884), against 1.85 % for a fresh item: 3.8x.
- **Fatigue still works.** Shown once before and not clicked: **0.65 %** (n=166k), about a third of fresh. Our
  missdecay / ratio idea transfers; its constants need re-fitting.
- **But repeats are rare.** 0.31 % of clicks are repeat clicks. Almost every user's past clicks are distinct
  items, so "most-clicked past click" is a **tie for nearly every warm user**. The count rule falls through to its
  tie-break on almost all rows. Picking *which* past click to re-offer, and what to offer the 14.6 % with no clicks,
  is where a learned scorer earns its place.
- Item appeal is flat (top 100 items = 5 % of clicks; item CTR 0.6 % / 1.7 % / 3.2 % at the 10th / 50th / 90th
  percentiles). It is a weak signal for the cold users.

## 3. What survives, what must be re-fitted, what is dead
**Survives (format-level, keep using):**
- `venue/solution` packaging: the `predict` generator, the 240 s anytime guard, valid-window and dedupe guards;
- `check_local`, `check-submission` and `build_zip.sh --set`;
- `nihal/profile_round.py`, `review_round.py` and the subagent setup.

**Re-fit or re-measure before trusting (code stays, numbers don't):**
- every r3b setting: `warm_rule` missdecay / ratio (#150), `warm_m`, `warm_early_h` (#152), `tie_decay`;
- the `new_user_item` / cold item (#149: the item ID is from the old world);
- lane A (`phase2/offer/`: LightGBM p(click) with SVD taste and co-click candidates). It was built for this exact
  format (organiser 3-item slates), so it should come back first.
- the replay harness. Robin's replay (`r3/robin/replay.py`) needs pooled labels, which won't exist until the
  round-3 labels. Until then the only harness is a **time split inside the feedback**: fit on days 0-1, score
  day-2 slates (within-slate log-loss and accuracy, user-bootstrap SE).

**Dead for now (inputs don't exist in round 3):**
- anything needing game history: rival mode / `br_*` (#147 consensus), `alt_hits`, own_prev, pooled-slate training;
- Phase-1 generator assumptions, `make_synth.py` as a stand-in, and any constant measured on rounds 1-2.

## 4. Work split (proposal; Luka and Adarsh confirm in chat)
One workstream each. Claim it in `CLAIMS.md`, work on a branch, report numbers with SEs against **W1's baselines**.
| # | Workstream | Issue | Suggested owner | Done when |
|---|---|---|---|---|
| W0 | Safety: r3b timing on 400k rows, valid entry in | — | **Luka** (VM) | check_local PASS with time logged, submitted |
| W1 | **Time-split harness + baselines** on round-3 feedback: uniform, past-click flag, fatigue flag, item CTR, decayed CTR (#89), lane A | #72 | Nihal | table in a note; everyone measures against it |
| W2 | Lane A retrain on round 3 (all rows, #109), tie-break among past clicks by lane A score | #109, #123 | Mithil | paired gain vs the r3b tie-break on W1 |
| W3 | Cold and zero-click users (14.6 %): CTR prior, event-index weighting (#105, #91) | #73, #105 | Anish | paired gain on day-2 cold-like users |
| W4 | Fatigue / re-offer constants re-fitted on round 3 | #150, #127 | Shaurya | missdecay / ratio refit + paired gain |
| W5 | **Learned taste at scale** (2M events = 11x round 2): MF / SASRec (lane B) / two-pass vectors as a lane A feature. This tests whether complexity now pays | #69, lane B | Adarsh + Tanmai | taste adds >= 2 SE over W1's counts model |
| W6 | Round-3 labels at 13:00: rebuild the pooled replay for round 4 | #85, #132 | Nihal / Robin harness | replay table for round 4 |

**Bar (unchanged):** a switch ships only with >= 2.5 SE on the split, both user halves positive, and check_local PASS.
With doubled rounds, the default is to ship the safe build. A switch is a bet only when its downside is small.

## 5. Issues
- **Reopened** for round 3: #72 (baselines), #73 (cold), #89 (decayed CTR), #91 (selectivity by impression
  count), #105 (cold fallback weighting), #109 (lane A refit on all rows), #69 (taste vectors).
- **On hold** (measured on rounds 1-2 only, so re-measure before use): #123, #147, #149, #150, #152. They stay open.
