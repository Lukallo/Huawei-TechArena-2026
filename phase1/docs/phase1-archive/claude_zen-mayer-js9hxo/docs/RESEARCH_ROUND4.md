# Research round 4: generator structure we haven't modelled yet (29 Oct 2026)

Goal: find the generator fact or modelling idea behind the ~0.833 board scores (we are at 0.8276), as a ranked list
of hypotheses we can test, with the top two tested on `VAL_DAY=4`.

**Verdict.** We found three generator mechanisms the docs don't describe (H1, H3, H5 below). All three are real and
reproducible. None of them adds anything to the stack: each measured gain is within ±0.00005, and every CI includes
zero. Two other leads were falsified by direct diagnostics. Nothing in this round beats the 0.8131 ceiling. The
remaining gap still looks like item-vector estimation and ensemble diversity, not a missing mechanism.

Scripts (repo root): `r4_reshow.py`, `r4_reshow_select.py`, `r4_lean_test.py`, `r4_skipdecay_test.py`. Outputs are in
`data/round4/` (`lean_test.log`, `skipdecay_test.log`, `reshow_rowflags.npz`). The other diagnostics were short
inline scripts; their numbers are quoted below.

## 1. Hypotheses, ranked by prior plausibility before testing

The search covered things the closed list doesn't: structure that is invisible to features built from counts and
taste, that might pay more with more data, and that a laptop team could find.

| # | Hypothesis | Why it could matter | What would falsify it | Status |
|---|---|---|---|---|
| H1 | **Per-user popularity lean.** The slate sampler shows each user items from a user-specific popularity level, and the same user parameter sets how strongly they prefer popular items when clicking | A per-user utility term η_u·log w_i is a user×item interaction that the sphere can't represent. It is estimated from ~100 impressions per user (label-free and eval-available) rather than ~13 clicks | Split-half reliability of the lean ≈ 0, or the click popularity slope flat across lean groups | **Real; stack +0.0000** |
| H2 | **Exposure state with time decay.** An item shown again soon after a skip or a click behaves differently (satiation or rebound; ACTOR-ALCHEMIST's FreshMF uses 12 h and 72 h decayed exposure counts) | We only have counts (`ui_imp`, `ui_clk`), with no timing | CTR of re-exposed rows flat in the gap since the last exposure | **Gap effect real; stack +0.00004** |
| H3 | **Re-shows are drawn from the generator's own visible last-20 list, recency-weighted** | If re-shows came from the full click history, they would expose hidden pre-window clicks | Old (out-of-window) clicked items re-shown at the same rate as in-window ones | **Window-only confirmed (explains H4's failure)** |
| H4 | **Hidden repeats.** 25% of users are capped at 20 history clicks at their first event. Their invisible earlier clicks would be re-shown and would show up as an excess of rare items | Would reveal hidden clicks, which are both taste evidence and repeat candidates | No excess of rare items in capped users' slates | **Falsified** |
| H5 | **Taste-bearing re-exposure.** Non-clicked items are shown to the same user more often than chance; maybe the sampler favours items near the user's taste | The slate would be taste evidence after all | Multi-shown items are not closer to the user's taste than single-shown ones | **Excess real (2×); taste-free** |
| H6 | **Order or ID leak** (slot, file order inside a timestamp tie) | Cheap and large if present | Click rate flat by slot and by position inside a tie | **Falsified** |
| H7 | **Item exposure drift** (lifecycles that would make eval items cold) | More data would pay off | Poisson dispersion of daily counts ≈ 1 | **Falsified** (re-confirms PROBE_TRANSFORMER §16) |
| H8 | **Nested no-click choice.** The existing IIA log (`logs_pt2/iia.log`) shows a competitor coefficient of −0.18 (SE 0.013) where MNL predicts 0 | A non-MNL outside option changes how P(any click) scales with slate quality, which matters for global AUC | The same coefficient on a twin simulated from MNL with estimated vectors | **Not tested (needs a twin run).** The GBDT's `*_evlse` features can already learn any monotone shape, so expected value is low |
| H9 | **Posterior-predictive item vectors** (average predictions over bootstrap-resampled or MCMC fits, not over refits of the same data) | Item error dominates. softmax(β·û·v̂) is not E[softmax], and β≈7 makes that gap large | Twin: bagged fits no closer to the Bayes score than a single fit | **Not tested (compute)**. The closest closed items are "consensus of fits" and POST_ITEM shrinkage |

## 2. Results

### H3 / H4: where re-shows come from (`r4_reshow.py`, `r4_reshow_select.py`)

Each train candidate is classified against the user's rebuilt click log before the event.

| Candidate class | Rows | Share | CTR | Re-show rate per distinct item per slate |
|---|---|---|---|---|
| In the visible last-20 history | 177,575 | 2.59% | 0.293 | **0.0168** |
| Clicked before but outside the window ("old") | 4,920 | 0.07% | 0.279 | **0.00085** (≈ chance for popular items) |
| Never clicked | 6,685,745 | 97.3% | 0.057 | – |

- The old-item re-show rate is flat at 0.0008–0.0009 whether a user has 1 or 60+ old items. The generator re-shows
  only from the list it hands out as `history_item_ids`.
- At an equal number of prior clicks, old and in-window items have the same CTR: n=1, 0.266 vs 0.264; n=2, 0.397 vs
  0.411. Whatever the repeat bonus is, it doesn't depend on the window.
- **Re-show selection is recency-weighted.** For history items that appear once: newest position 0.038, positions
  1–2 0.031, 3–5 0.022, 6–9 0.013, 10–14 0.0077, 15–19 0.0042. Re-show slots per slate are ~0.27 whatever the
  history length (P(shown) × length = 0.26–0.29).
- **Selection doesn't depend on taste.** P(shown) falls slightly with leave-one-out taste cosine (0.0165 → 0.0139
  across quintiles). That is the direction the fit bias predicts (skipped re-shows push vectors away), so there is no
  taste signal to take.
- **H4 falsified.** Among never-clicked candidates, the share drawn from the bottom 10% of impression counts is
  0.0986 for capped users and 0.0997 for uncapped users. Hidden clicks are never re-shown, so they leave no trace.

Eval-availability: not applicable; this is a diagnostic. Verdict: the re-show mechanism is fully observable, and the
pipeline already has `in_hist_cnt`, `in_hist_rank` and `in_hist_age_h`. Closed.

### H1: per-user popularity lean (top-ranked; `r4_lean_test.py`)

**Diagnostic (train, all days).** The lean is the mean log impression count of a user's non-repeat candidates.

| Statistic | Value |
|---|---|
| Split-half reliability of the lean (odd vs even events, users with ≥50 rows per half) | **0.765** (16,167 users) |
| Same, with day-local impression counts (rules out item drift) | 0.749 |
| Between-user SD of the lean vs within-half noise SD | 0.124 vs 0.064 |
| Correlation of the lean with user CTR / with log event count | 0.026 / −0.002 |

Click popularity preference, cross-fitted: the lean is estimated on odd events. The slope comes from a
conditional-logit fit of the click on within-slate log impressions, on even, clicked, repeat-free events with about
21k events per quintile.

| Lean quintile | Slope on within-slate log impressions |
|---|---|
| 1 (lowest) | −0.110 |
| 2 | +0.024 |
| 3 | +0.099 |
| 4 | +0.158 |
| 5 (highest) | +0.297 |

The generator has a per-user "mainstreamness" parameter. It tilts both the slate sampler (P ∝ w_i^α_u, α_u from
about 0.64 to 1.35 at the 5th–95th percentiles) and the click utility (≈ η_u·log w_i, with η_u rising in α_u). This
is the choice-set confounding pattern of
[Tomlinson, Ugander & Benson (2021)](https://arxiv.org/abs/2105.07959), here driven by a user parameter, not by taste.

**Expected size.** η_u varies by about ±0.2 per log unit, and the within-slate SD of log impressions is about 0.6. The
η_u heterogeneity therefore adds about 0.1 logit of utility spread, against about 2 logits from taste (β·sd(cos)).
It is real but small.

**Stack test.** Residual LightGBM from init_score = logit(pva_lgb) on the 141 features, plus: shrunk user lean and
its count, the candidate's log impressions relative to its own slate, the target slate's lean, the lean × candidate
interaction, and a click-based popularity preference with its interaction. 2-fold by user, 300 rounds; 150-draw
paired user bootstrap.

| Arm | Residual AUC | vs none [95% CI] |
|---|---|---|
| none | 0.81239 | – |
| + lean features | 0.81237 | −0.00002 [−0.00015, +0.00012] |
| + lean + popularity preference | 0.81238 | −0.00001 [−0.00016, +0.00013] |

Eval-availability: yes. Inputs are pre-cutoff train slates and clicks plus the target slate's own 10 items.
Verdict: **the mechanism is real and adds nothing.** `h_pop_mean`, `pop_vs_hist` and `i_imp` already carry what
little it is worth.

### H2: exposure state with time decay (`r4_skipdecay_test.py`)

**Diagnostic (train days 1–6, rows already shown to the same user before).**

| Previous exposure | Gap 0–6 h | 6–24 h | 24–72 h | >72 h |
|---|---|---|---|---|
| Skipped (82,941 rows) | 0.124 | 0.106 | 0.085 | 0.070 |
| Clicked (86,853 rows) | 0.315 | 0.314 | 0.305 | 0.300 |

After a skip, CTR roughly halves between short and long gaps. That is the opposite of satiation
([Leqi et al., rebounding bandits](https://arxiv.org/abs/2011.06741)). It is most likely composition: short-gap
re-shows are history re-shows and popular items. After a click, CTR is flat in the gap.

**Stack test.** Same frame, adding hours since the last exposure, whether that exposure was clicked, decayed exposure
counts with 12 h and 72 h half-lives, skips since the last click, and hours since the last click. Only 8,651 of
479,280 validation rows are re-exposures.

| Arm | Residual AUC | vs none [95% CI] |
|---|---|---|
| none | 0.81239 | – |
| + decay features | 0.81243 | +0.00004 [−0.00009, +0.00016] |

Eval-availability: yes. Every earlier exposure precedes the cutoff, and validation targets are first events after
it. Verdict: **closed.** It is too few rows to matter, as C2 in TechArena-fresh/PLAN.md predicted.

### H5, H6, H7: short diagnostics (inline scripts)

- **H5.** Non-clicked (user, item) pairs shown more than once: 72,760 observed. Chance predicts 34,881 under global
  popularity and 37,099 with per-user exponents, so there is about a 2× excess. The items are taste-free: mean cosine
  to the user's click taste is −0.029 (shown once), −0.062 (twice) and −0.097 (three or more), against +0.54 for
  clicked pairs. Multi-shown items are popular (mean log impressions 5.08 → 5.63 → 6.08). Repeat gaps have a median
  of 47 h. Not a taste channel. Closed.
- **H6.** Click rate by slot is 0.0625–0.0632. Has-click by relative position inside a timestamp tie group is
  0.628–0.630. No leak.
- **H7.** Daily per-item impression counts have variance/mean 0.997 (40,613 items). Day 0 vs day 6 correlate 0.906,
  the same as day 0 vs day 1 (0.907). Rates are fixed.

## 3. What this leaves, and what to do next

1. **No generator fact found that the stack can use.** This round adds three real mechanisms to the generator
   description:
   - re-shows come from the visible window, recency-weighted;
   - a per-user popularity lean in both exposure and choice;
   - about 2× excess re-exposure of popular items.

   The GBDT's existing count, popularity and history-rank features already cover each of them, as measured.
2. **The ~0.005 gap is most likely estimation quality plus ensemble diversity, not structure.** This matches the
   twin result (estimation error dominates) and the prjkt-avengers report. The ACTOR-ALCHEMIST package
   ([repo](https://github.com/ACTOR-ALCHEMIST/tech-arena-phase1); README and `models.py` read) gets its score from a
   wide feature set across many embedding families (ALS, SGNS, spectral, two snapshots of an exposure-trained
   free-embedding MF, long-trained sphere fits, Procrustes consensus) plus a frozen 95%-weight V30 ensemble. Its
   README says no single new mechanism is involved.
3. **Recommended next steps, in order (expected gains are estimates, not measurements):**
   - **H8 null (30 min, diagnostic only).** Run `pt2_iia.py` on a twin warm-gate file. If the twin also shows a
     competitor coefficient near −0.18, the IIA signal is noise in the estimated vectors, and the choice-rule line
     closes for good. If the twin shows ~0, fit a nested outside option in the MNL nets, where the GBDT can't
     extrapolate. Expected value 0 to +0.0003.
   - **H9 posterior-predictive features (a day).** Fit 8–16 sphere fits on user-bootstrap resamples (not reseeds;
     closed item "consensus of fits" used the same data). Average the predicted per-candidate softmax probabilities,
     not the vectors, and add the mean and spread as features. Gate first on the twin: does the bagged score move
     toward the true-vector score? Expected 0 to +0.0005. Note the 6.6 GB peak per pipeline run.
   - **Lean-aware companions in WARM.** Draw the 9 pseudo-slate companions of each warm-up click from w^α_u, not w.
     That makes the warm-up likelihood match the real sampler (H1). Expected ≤ +0.0003, because WARM itself was
     +0.00075.
   - Otherwise put the remaining days into team blending and seed or config diversity. That has been the only
     reliable source of +0.0005 steps.

All residual tests use the same frame as `small_levers.py`, and their "none" arm is paired. Note that the residual
frame scores 0.81239 against 0.81292 for the base, so 300 rounds on half the validation set loses about 0.0005. A
gain under 0.0001 would be hidden either way, so this doesn't change any verdict above.
