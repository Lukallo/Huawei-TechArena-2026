# Within-slate interaction offsets: replication, ensembles and transfer (vincent, 4 Nov 2026)

Lane: validate the within-slate interaction family independently, test whether many small signals add up, and give a second
opinion on the bundle. All numbers use the house splits (rng 0, 2 reps x 2 halves). Selection is on halves {0,1} and
confirmation on halves {2,3}, with an event bootstrap on the stitched confirm halves. Code is on `loop-vincent` (`box/vincent_*.py`).

## 1. Independent taste sources (built from scratch, everything before the cut)
- BM25-weighted user x item click-key matrix, truncated SVD k = 8/16/24/32/48; item-item PPMI (user co-click) SVD k = 8/16/32.
- Click keys = a deduplicated set of (user, item) pairs from train clicks before the cut plus history entries before the cut.
  No val user has a key that is visible only after their val event (leak audit, 03:2x).
- Within-slate AUC on clicked val events: svd24 0.742, ppmi16 0.740, svd8 0.671 (pop 0.534). These are strong tastes.

## 2. What replicates across taste constructions (P5 base)
| family | result with independent taste | verdict |
|---|---|---|
| pop x taste (within) | svd24 +33e-6, svd8 +31e-6, ppmi16 +44e-6 (4/4); avg of 3 +52e-6, P 0.986 | **robust** (re-earned s2pt) |
| ctr x taste | ppmi16 +41e-6, svd24 +25e-6 | robust, weaker |
| taste x user evidence (#events, #clicks, keys, hist len, days, recency) | -12..+5e-6, none 4/4 | **does not replicate**: lives only with the blend's own taste (R25 / K24 / b14) |
| slate max / mean taste (event level) | -3..-17e-6 | does not replicate (t_b14_max is b14-specific) |
| taste x has-click rate (E), taste x hist len, item recency squared (E) | <= +8e-6 | do not replicate |

The averaged column pt3s2 = within(avg3pop + s2pt) gave +60e-6 (P 1.000). Fourteen averaging variants formed a plateau of
+/-5e-6 around it, so the pick was not lucky.

## 3. Learned ensembles of many tiny offsets: negative
- A pointwise L2 logistic fit on 96 within-slate columns gave -0.0003: the columns end up correcting the base's calibration.
- An L2 pairwise (RankNet, AUC-surrogate) fit with a free base scale gave -0.0004 on 96 columns. On the 9 pop-family columns it
  gave +14e-6, against +55e-6 for their plain average.
- **Conclusion:** learned weights over many sub-bar within-slate signals lose. Only equal-weight averaging of one family helps.

## 4. Slate substitution (new family, IIA violation)
- slatesim: an item's mean cosine to its 9 slate-mates, taking the within-slate part after residualising on the item's own
  hubness. g is negative on all 8 embeddings. B176 +31e-6 (P 0.91).
- slateatt: the same similarity weighted by the softmax of an out-of-sample member score over the slate-mates. B176 +64e-6
  (P 0.97); the SVD-only and PPMI-only halves give +57e-6 and +53e-6.
- jules's cdm (cosine to the slate centroid on the b14 / R25 vectors) is the strongest form and replaced slateatt.
- **The effect is stationary.** The same conditional logit fitted per period gives a slatesim coefficient of -0.097 +/- 0.008
  on val and -0.094 +/- 0.006 on day 6. hattori's adversarial read agrees.
- **But its offset gain on day 6 is small.** cdm on val is +80..130e-6 over every single pool-member base, yet only ~+2e-6
  over box5's day-6 base. On the day-6 rows, C4-trained vectors give the same result, so refitting the vectors is not the cause.
  A label-free probe also shows the eval-side members price substitution exactly like the val-side ones, so there is no
  double counting from the C7 refit. The day-6 gap is not explained. cdm ships at half its val-optimal g.

## 5. Covariate shift and support checks of bundle inputs (val C4 / d6 C6 / eval C7)
- **Item age is left-censored.** Its within-slate sd is 0.0225 / 0.0165 / 0.0132, about 40 % smaller on eval, and it shrinks
  further on eval days 3-6, which val never covers. The i_age x h_len pieces were dropped, and agevi died on day 6
  (-25e-6, P 0.03).
- Log clicks, log impressions, CTR, taste and repeat have the same within-slate spread at all three cuts, so they transfer as built.
- **gA5's i_lastclk^2 [E] piece drifted on eval days 3-6** (+0.6 .. +2.5 val-sd), because item last clicks are frozen at the cut.
  box1 day-demeaned it (gA5comp_dm), and I verified the drift is gone (day means <= 0.02 sd).
- anti10 is heavy-tailed (eval max 24.8 val-sd). The build now winsorises every offset column at the val 0.1 / 99.9 percentiles.
- Day-6 rows cover a single day, so they under-test event-level time features: item-age event-mean sd is 0.043 on d6 vs 0.14 on val.

## 6. Two-period (val + day 6) screens
- Of 96 label-free within-slate columns, only impressions x CTR passes both periods (val +17e-6, d6 +10e-6). It independently
  replicates box1's i_limp x i_ctr [W].
- Taste x evidence flips sign between the periods (dead on val; g < 0 and +20..47e-6 on d6). pop x taste does the reverse.
- In the pre-registered test on the P7 base, 0 of 5 columns passed (slatesim, slateattlf, avg3pop, avg3ctr, mycdm8);
  slateattlf has opposite g signs in the two periods.
- On day 6, inside the bundle, the base-independent pieces hold (i_limp, anti10, cdm each about +20e-6). The f24 -> jb015bu03
  swap reverses (-96e-6 on my d6 harness; box5 -70..-90e-6). Standalone AUC is not the reason: jb015 is also weaker than f24
  standalone on val, where it still wins as an offset. Its val gain sits on day 0 and with mid-evidence users.

## 7. Verification
`box/vincent_verify_build.py` recomputes the eval offset increment with independent code. It fits the common rank scale and
checks the format, rank agreement and each component's weight ratio. P7 (f3550c10) and P8 (acee666d) both PASS: Spearman to
probit(P5) plus the increment is 0.9999996 / 0.9999947, and every component ratio is 0.98-1.14.

## Lessons
1. Replicate across constructions before stacking. Interactions built only on the blend's own taste are corrections to that
   taste, not independent signals.
2. Average within one family; don't learn weights across many weak offsets.
3. Check every input's distribution per day since the cut. Censored time features (item age, last-click recency) change meaning
   on eval.
4. A second period (day 6) catches what val cannot. Pre-register before looking, because comparing arms on d6 turns it into a
   selection set.
