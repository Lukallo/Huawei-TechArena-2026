# Literature pass: sim-to-real for recommender twins, and estimation at the cold-start noise floor (osprey, 3 Nov 16:3x)

Asked by Marsellus (16:16): one pass over (a) learning from simulator twins with a known sim-to-real gap, (b) estimation at the
noise floor for cold users / rare items in choice models; at most 3 testable proposals, each naming its NEW signal. No compute yet.

## What the literature offers, mapped to what we already know today
| Line | Source | Status against today's results |
|---|---|---|
| Calibrate the simulator to logs (EM / adversarial training) | RecSim NG (Google, 2021); KuaiSim (2023, pretrained user-response models on logs) | That is what twin v3 -> v5 did (indirect inference, R53 measure, cos-rank tail, coherence); v5 still adversarially separable (AUC 0.678, box4), gap = per-event history composition |
| A FAMILY of simulators + an environment-parameter extractor instead of one perfect twin | Sim2Rec (Chen et al., 2023: 'a user simulator with no reality gap is unrealistic') | untested here (proposal 2) |
| Off-dynamics correction: reweight / correct sim transitions by a real-vs-sim classifier | S2R-Rec (NeurIPS 2021, reward correction from domain classifiers) | untested here; directly targets R70p's measured -0.0012 domain gap (proposal 1) |
| Empirical-Bayes MNL individual estimates from mixture priors | Kamakura & Wedel (JBES 2004) | covered: R53 / R54 / R58 / R61 show the members already carry evidence-dependent shrinkage; R57's honest event head is at the floor |
| Feature-conditioned prior for cold items (net maps context -> prior parameters) | BayesCNS (2024, search cold start) | the needed context (exposure group / first-seen / exposure SVD) carries NO taste signal here: R65 z = +0.3 / -0.5 for items; slates are not taste evidence (RESEARCH_LOG). Falsified for this data |
| Amortised posterior estimation trained on simulated tasks (NPE, tabular foundation models for choice) | SBI benchmark (Lueckmann 2021); TabPFN-style choice models (2026 preprint) | the twin-trained amortised estimators are R18 (items, the day's biggest vector gain) and R26 (users, small); SBI posteriors tend to be overconfident (Hermans 2022), consistent with R45-R49's posterior line dying |

## Three proposals (ranked; all low prior, each with a 30-min test on existing files)
1. **Discriminator-reweighted twin head (S2R-style off-dynamics correction).** NEW signal: none in the features; it attacks
   the measured twin->real domain gap of R70p (-0.0012), the only thing standing between the clean p* label (+0.0003 vs the
   twin's own 0/1) and a gain. Weight each twin training event by w = c / (1 - c), c = box4's R68 adversarial classifier score
   for that event (clipped at the 99th pct), retrain the R70p p* family on tw5s6 with those weights, apply to real K24 val.
   Test: standalone vs the real-0/1 family (0.81440). Prior ~10% to beat the real family at all, and even then the ceiling is
   about +0.0003 standalone (the label-noise gain), likely 0 over combo13.
2. **Twin ENSEMBLE head (Sim2Rec-style).** NEW signal: robustness to the twin's unknown parameters. Pool twins v3 / v4 / v5
   (and the v5 sweep arms WS / VHC, already built: 9 twin dirs on box6) with their generator parameters as context columns,
   train the p* head across all of them, apply to real with the context set to the calibrated v5 values. Test as R70 (light
   recipe, 10 min, since the light recipe is where twin heads showed a gain): (b) vs R70's single-twin (b). Prior ~10%.
3. **Per-event history composition in the twin (the v6 fix box4 identified), only as a fidelity tool.** NEW signal: the
   real history's per-event structure (recent-20 window coherence 0.313 vs twin 0.28x), possibly from re-shown items or
   session-local re-clicks. 30-min test without a new twin: on real, compare per-event coherence of the last-20 window vs a
   random 20 of the user's clicks; if the window is MORE coherent than a random subset, real taste has short-term locality
   (a drift the C3-C4 stability test cannot see, because it averages over whole histories), which would be the first new
   real-data signal of the day (a recency-weighted user vector for the last-20 window). Prior ~15%; RESEARCH_LOG's 'recency
   hurts' argues against it, but that was measured on the full-history centroid, not the window.

Recommendation: 3 first (cheapest, and the only one that could name a new real-data signal); 1 and 2 only if the team wants
to keep the twin line alive.

Sources: RecSim NG (research.google/blog/flexible-scalable-differentiable-simulation-of-recommender-systems-with-recsim-ng/),
KuaiSim (arxiv.org/pdf/2309.12645), Sim2Rec (arxiv 2305.04832), S2R-Rec (neurips.cc/virtual/2021/48857), Kamakura & Wedel 2004
(econpapers.repec.org/RePEc:bes:jnlbes:v:22:y:2004:i:1:p:121-25), BayesCNS (arxiv.org/pdf/2410.02126), SBI benchmark
(arxiv.org/pdf/2101.04653), tabular foundation models for discrete choice (arxiv.org/pdf/2607.13314).
