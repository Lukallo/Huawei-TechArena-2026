# Reframe — what 0.8327 on the public board tells us

Board on 25 Oct: #1 free lunch **0.832734**, top 10 at 0.8272, us (Learn2RecSmartly) **0.825154, 20th of 48**.
On 21 Oct the leader was 0.8274, and our self-consistency number said ~0.827 was about the limit for our model.
Several teams have since jumped +0.01 to +0.05 (Team Signal 0.773 → 0.827, prjkt-avengers 0.814 → 0.829).
So something is learnable that our framework says isn't there. Either the board was rescored,
or (more likely) a mechanism spread through the field. This doc lists every load-bearing
assumption, why it might be wrong, and the cheapest test that would break it.

## 1. Why "~0.826 is the limit" was never a limit

- The "expected AUC under our probabilities" number (0.8268, `docs/EXTERNAL_BRIEF.md`) is the AUC *if our model
  were the generator*. It bounds our model class, not the data.
- The same diagnostic said **actual 0.8305 > expected 0.8268**: we are *underconfident*. Reality is
  more deterministic than our MNL thinks. That is direct evidence the generator is **not** our model:
  either the noise is not Gumbel/logit, the effective β is higher on some structure we smear out, or there
  are latent variables we average over.
- The "near the information limit" result (cos-to-truth ≈ 0.91) comes from `twin.py`, which re-simulates
  clicks **from our own fitted generator** (our U, our V, popularity-sampled slates, β/γ/c₀/σ we fitted).
  It is circular: it only shows we are near the limit *inside our assumed model*. It cannot detect a
  mechanism the twin doesn't contain.
- The real oracle ceiling (perfect within-slate ranking) is ~0.95. There is a lot of room.

## 2. Load-bearing assumptions, ranked by how much they would explain

| # | Assumption | Evidence it rests on | How it could be wrong | Kill test (cheap first) |
|---|---|---|---|---|
| A1 | **Has-click is a per-user constant** c_u ~ N(2.8, 0.6²) plus slate quality | MAP fit; "event-level has-click model ≈ 0" | The biggest oracle gap (0.68 vs 0.79–0.90) is here. The no-click utility may depend on things we didn't feed a has-click model: time since the user's last *event* (not click), events per day, consecutive no-clicks, number of impressions of the same items, eval lag | Fit a pure event-level has-click GBDT on **only** event/user-activity features (no taste), measure event-AUC on `VAL_DAY=4`. If it beats the UCU term clearly, A1 is wrong |
| A2 | **Slates are (nearly) independent of user taste** ("weakly taste-correlated") | correlation of slate mean with our U | If the candidate generator samples near the user's **true** vector, the slate itself is evidence about taste — in **eval too**, where there are no labels. Our Rocchio *subtracts* shown items, the opposite sign | Correlate the eval-like held-out click item with the mean of *that event's own* slate vs a random slate. Add "slate centroid" as a taste observation with a free (possibly positive) weight |
| A3 | **Logit choice** with one β for everyone | MNL fits well; β ≈ 4.7 | Underconfidence (§1) says the choice is sharper: per-user β (temperature), probit/max-utility threshold, or "click iff best utility > threshold" | Fit per-user β (shrunk) by MAP; compare against a threshold/probit likelihood on the twin vs real calibration curves by top-1 margin |
| A4 | **Taste is static, one direction per user** | recency weighting hurts; sphere uniformity | A *mixture* (2–3 directions per user, each event picks one) is also uniform on the sphere and would look static on average, but every vMF/mean estimator blurs it | For users with ≥15 clicks: fit 1 vs 2 vMF components; check held-out log-lik. Also: is the clicked item closer to the *nearest* past click than to the mean? |
| A5 | **No item bias, items fixed** | sphere fit without bias term | Item *attractiveness* or a popularity/novelty term in utility (not taste) would show up as residual item effects for rare items, which we shrink to zero | Item-level residual: (clicks − Σ predicted) per item, z-scored, split-half correlation. Non-zero → real item term |
| A6 | **Repeat bonus = indicator for last-20 clicks** | repeat-form variants tie | The generator may use *all* past clicks (warm-up included), or exposure count (shown-but-not-clicked repeats → fatigue). History is truncated to 20, so the true repeat set is partly hidden | Effect of an item clicked >20 clicks ago (recoverable from earlier events' histories) vs never clicked |
| A7 | **The eval file holds no label-free information** | never tested properly ("pseudo-labeling ≈ 0" is a different thing) | Eval slates (52,939 events) are extra slate observations; eval lag (time since cutoff) is a proxy for user activity rate; eval histories may contain clicks the train file never shows | Add eval slates to the taste/slate fit; add lag/activity features to has-click; diff eval histories against reconstructed train click logs |
| A8 | **Our validation split reproduces the board** | `VAL_DAY=4` matched v16−v14 | It was calibrated on *small* gains inside our model class. A new mechanism (e.g. A1/A7) might move eval and the split differently | Keep `VAL_DAY=4` but also build a **first-event-per-user after a fake cutoff** split that copies the official selection exactly |

## 3. What a "full reframe" looks like

Stop treating it as "taste model + GBDT polish". Treat it as **reverse-engineering the simulator again
from scratch, assuming our model is wrong**:

1. **Residual hunt first, no new models.** Take the current best predictions on the eval-like split and
   look for structure in the residuals (y − p) by: user activity, lag, events-per-day, consecutive no-clicks,
   item exposure count, slate-centroid ↔ user cosine, top-1 margin. Anything with a stable non-zero slope
   is a missed mechanism. This is cheap and decides where to spend time.
2. **Separate the two problems** global AUC mixes: (a) which candidate in the event (near-maxed, ~0.81),
   (b) does the event have a click at all (0.68 — the gap). Build (b) as its own model with its own features,
   then combine `p = P(has click) × P(item | click)` instead of letting one GBDT learn both.
3. **Make the twin falsifiable.** Re-simulate with each alternative mechanism (A1–A6) switched on and check
   which one reproduces the real data's statistics that our current twin misses (the underconfidence gap,
   no-click rate by user activity, calibration by top-1 margin).
4. **Use the eval file transductively** (A2, A7) — label-free, allowed, and the most likely thing a field
   of teams found all at once.

## 4. Order of work

1. Residual hunt (§3.1) on the eval-like split — 1 day, answers which of A1/A2/A5/A7 is live.
2. A2 slate-centroid test — an hour; if positive, it is a large, label-free gain in eval.
3. A1 standalone has-click model with activity/lag features.
4. A3/A4 likelihood comparisons on users with long histories.
5. Only then: rebuild the pipeline around whatever survived.
