# Round 5: what could be worth +0.004 in 36 h, and leak audit (30 Oct 2026)

Context (from the coordinator, 30 Oct board): Cybots +0.0046, What?! +0.0038 (now 1st, 0.833064), Triple T +0.0033,
TU Dublin 0.8310 to 0.8329. Nine teams sit in 0.8320–0.8331. We are 23rd at 0.827633 and the line is 0.830441 (+0.0028).
Our blend steps have been about +0.0005 each.

No public source explains the jumps (see `02_other_teams.md`). Everything below is inferred, and leaks are labelled.

## Leak audit: what eval-time information exists about the eval event?
Eval rows carry timestamp, time_bucket, day_type, the history (clicks strictly before the event) and the 10 candidates.

| Channel | Leak? | Reasoning | Status for us |
|---|---|---|---|
| Later events of the eval user | **Not available** | Eval holds only each user's first event after the cutoff, and train ends at the cutoff. Nothing after the eval event is released | n/a |
| Other users' eval histories | **No post-cutoff info** | Each eval history ends before that user's own first post-cutoff event, so every click in any eval history is before the cutoff | n/a |
| Eval timestamp: time since cutoff, time since the user's last event | Label-safe, eval-available | If event rate correlates with c_u, it predicts has-click | Already features: `hrs_since_cut`, `u_since_last_imp_h`, `h_since_last_h` |
| Eval slate composition (re-shown items, co-shown items) | Label-safe | The sampler re-shows recent clicks and over-exposes skipped popular items, so the slate reveals the user's own past | Already in: repeat features, SLATE=1 (+0.00036) |
| Eval-set item exposure counts (transductive) | Label-safe | Fixed Poisson exposure, little information | Closed (+0.00005) |
| rowid / event_id / file order | Organisers say random | FAQ: "random identifiers assigned at export time". abraham0-alt EDA: CTR spread by rowid rank 0.0009 | Closed |
| **Leaderboard probing** | **Exploit, not a data leak** | 10 submissions a day × 14 days. Flipping a block of rows and reading the public AUC change reveals block-level label sums. With 30% public rows this is too coarse for +0.004 on the private part. The organisers say they review submission histories | Not recommended. Flagged |
| **Cross-team blending** | **Rule breach** (webinar about 35:08) | Two teams at 0.832 with different models, blended, could gain +0.001 to +0.003. Convergence of nine teams into one band fits this | Flagged as a possible explanation, not something we should do |

**I found no data leak worth +0.004.** The eval design closes the obvious "later slate" leak.

## Legitimate single discoveries that could be worth +0.004 (ranked by plausibility)
1. **Much better item vectors from a heavier joint fit.** The twin shows a perfect estimator is worth +0.09. A team with
   GPUs fitting a full MNL over every train slate, all warm-up pseudo-slates and many bags could plausibly sit +0.005 above
   our CPU pipeline. This fits ACTOR-ALCHEMIST (many embedding families) and prjkt-avengers (GPU stacking). It does not fit a
   36-hour jump unless a new GPU run landed. For us: no GPU, 6.6 GB peak, so the lever is not reachable at scale.
2. **Better has-click (between-event) prediction.** Global AUC is about 100% cross-event pairs (`04_global_auc...`). A
   discovery such as a correct per-user c_u estimator, or a non-MNL outside option (H8: IIA competitor coefficient −0.18
   where MNL predicts 0), moves every row of an event together. That is the only kind of lever whose size per insight
   could be +0.004. H8 is not yet tested on a twin. That is the one internal item I would run: 30 min, `pt2_iia.py` on a twin file.
3. **The sequence or "generative" direction the organisers pushed** (SASRec/TIGER/HSTU in the slides). We closed it: taste is
   static. A team could still gain from a transformer over history plus slate, simply as another strong estimator family
   in a blend. That gives ensemble-sized steps, not +0.004.

## Angle 5 (other)
- **Distillation into one model** (for runtime or explanation): selection is by score only (webinar about 34:06), so it adds
  nothing to Phase 1 selection. It **is** useful for Phase 2, where the submission is executable code with a hard
  wall-clock limit. Defer it until after 4 Nov.
- **Phase 2 is the same kind of simulator**, with the agent choosing an offer. Our reverse-engineered generator
  (`twin_ceiling.py`) is a ready offline environment for Phase 2. This is worth more than any remaining Phase 1 lever if we qualify.
