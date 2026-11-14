# Issue #105: index-weighted cold fallback. Pre-registration (written before any real run, 14 Nov ~13:47 UTC)

Lever: for users with no history, rank items by clicks (or smoothed CTR) where each fit click/impression is weighted by
w = sqrt(idx+1), idx = the clicking user's event index (number of that user's events strictly before this event,
counted over the fit data only, which is all before the cut, so no leakage across the cut).

## Data facts found before writing this (counts only, no arm evaluated)
Round-1 feedback covers 6-8 Jan; every user's first event is on day 6. Users with no events before the cut on the
test side: 0 on day 7, 0 on day 8, 0 in the last 20 %. **So the cold-like set is empty on all three splits.** As the
brief says, the primary metric is therefore computed on **all users' test-side clicked slates, scored by a
history-free scorer** (the arm's item score, ignoring the user). This measures item ranking quality for a user we know
nothing about, but on warm users' slates. The catalogue's validity windows start on 9 Jan, so offline validity is
taken from display: an item is valid at time t on the test side if t lies between its first and last display on the
test side.

## Splits (primary)
S1 fit day 6 -> test day 7; S2 fit days 6-7 -> test day 8; S3 fit first 80 % of events by time -> last 20 %.
Secondary, reported but NOT part of the bar (closest to real cold users): S4 user hold-out: a random 20 % of users
(seed 0) are held out; fit on the other 80 % users' day-6 events; test on the held-out users' day-6 events (their
genuinely first events). Contemporaneous, so it flatters any popularity arm equally.

## Arms (scores fitted on the fit side only)
a. **shipped default fallback** as `_set_popularity` builds it: clicks in the last `recent_days`=7 days before the
   newest fit event (= all fit clicks here), ties by all clicks; offer = the top item valid at the row's time (no
   spreading; every user at that time gets the same item). (When the model loads, cold rows actually get lane A on an
   empty history; that needs a trained model per split and is not replicated. COLD_R2: it also gives one item.)
b. **cold_k smoothed CTR**, prior 300: (clk + 300 m)/(imp + 300), imp = pooled-slate impressions (an item once per
   slate), m = global CTR; offer = crc32(user) % K over the top K=20 valid at the row's time (COLD_R2 pick).
c. **index-weighted popularity**: sum of w over fit clicks; offer as (a).
d. **index-weighted smoothed CTR**: weighted clk and imp (weight of the impression's event), prior 300 * mean(w),
   m = weighted global CTR; offer as (b).
e. **shuffled-index control**: idx permuted across fit events (seed 0), then (e-pop) as c and (e-ctr) as d.

## Metrics
- Primary: slate_acc on test-side clicked slates: 1 if the arm's top-scored displayed item is the clicked one
  (score ties split evenly: credit 1/#tied when the clicked item is among the tied maxima).
- Secondary: realised test-side CTR of the item each arm would OFFER, per test-side event (all events, not only
  clicked; offer per row as defined above); realised CTR of item i = test-side clicks / test-side pooled impressions.
- SE: two-way (user x item) bootstrap, B = 400, Poisson(1) weights per user and per item, row weight = w_user * w_item
  (item = the clicked item for slate_acc; the offered item of each arm for offer CTR). Paired differences vs arm (a)
  per replicate.

## Bar (decided now)
PASS if arm c (or arm d) beats arm (a) on slate_acc by >= +0.005 AND >= 2 SE on the mean over S1-S3 (SE of the mean =
sqrt(sum SE^2)/3, splits treated as independent), and the difference is positive on every one of S1-S3, and the matching shuffled control (e-pop vs a for c; e-ctr vs b for d)
is within 2 SE of 0 / below the bar. The index effect proper is also reported as c - a and d - b. The offer-CTR metric
is reported; a lever that passes slate_acc but lowers offer CTR by > 2 SE on any split is flagged, not shipped
silently. Anything else: DEAD.
