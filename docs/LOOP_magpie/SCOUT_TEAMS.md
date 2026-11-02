# SCOUT_TEAMS — public team backgrounds, TechArena 2026 Ireland (magpie-scout-2, 2026-11-02)

## Bottom line
Almost nothing about these teams is public. No team list, team pages, finalist page or affiliations are
published for the 2026 Ireland edition anywhere I could find. Treat everything below as weak priors, not intel.

## What was checked (public pages only)
- techarena-ireland.hackathon.com (BeMyApp): the landing page shows only the challenge title "Generative Sequential
  Recommendation Under Constraints", "registrations closed", eligibility (students at Irish universities, BSc/MSc/PhD,
  teams of 3-8), and organisers (Huawei + Huawei Ireland Research Centre). There is no team or participant listing.
  /teams returns a 404.
- huawei.agorize.com: no 2026 Ireland challenge is listed (only past Ireland editions from 2023 and 2024, plus Munich 2026).
- Web searches for each distinctive team name (Latent Space, NextToken, Cybots, CSDT, Slopify, P3 Labs,
  prjkt-avengers, The Dark Triad, PROMETHEUS) combined with TechArena/Huawei: zero hits. No public GitHub repos
  for "techarena 2026" recsys/slate turned up.
- Context only: Huawei Ireland Research Centre's 2026 public job ads for personalization/recommendation roles
  (huaweiireland.teamtailor.com/jobs/7730755-...) describe the host lab's focus as semantic-ID representations,
  transformer sequential recommendation, efficient long-sequence attention, and unified recall+ranking
  (generative recommendation). This tells us what the organisers value, not what teams do.

## Per-team (only where something can be said)
| Team | Affiliation (source) | Group focus | Method hypothesis |
|---|---|---|---|
| Technological University Dublin | Name only (board). No public team page. | TU Dublin has applied-AI/data-analytics groups. No public recsys-challenge record links to this entry. | Probably a solid applied-ML stack (GBDT + engineered features). No specific signal. |
| Latent Space, NextToken | Names only. No affiliation found. | Names point to latent-factor/embedding (Latent Space) and LM/next-token (NextToken) thinking. | Latent Space: MF/embedding models, possibly a VAE-style user latent. NextToken: transformer/generative next-item modelling, which fits the challenge title. Our SASRec-style sequence nets are dead on val, so if NextToken gains anything it is likely from embeddings fed into a GBDT, not from the net alone. |
| All others (Cybots, CSDT, Team Signal, What?!, Slopify, free lunch, P3 Labs, prjkt-avengers, YLZ, Nova, PROMETHEUS, The Dark Triad, access-1) | Nothing public. | n/a | n/a |

"free lunch" may nod to the no-free-lunch theorem, which hints at ensembling. That is pure speculation.

## Method hypotheses that look NEW relative to our stack (ranked, low-confidence priors)
1. **Semantic-ID / item-tokenisation features** (the host lab's own focus): quantise item vectors with RQ-VAE or
   hierarchical k-means codes, then compute click-share and target encoding at each code level (coarse to fine). This
   pools sparse items in a different way than our SVD/ALS lineages do.
2. **Within-slate listwise / set-aware scorer** (transformer or DeepSets over the items in a slate, trained with
   softmax/listwise loss). This differs from our MNL by learning item-item interactions inside the slate
   (decoy/compromise effects) rather than an IIA utility. Low cost to test as one extra blend member.
3. **Two-tower / contrastive user-item embeddings** (in-batch negatives drawn from exposure) as GBDT features. This is
   a different inductive bias from ALS/WALS factorisation.
4. **DCN-v2 / DeepFM-style CTR net on the same feature table**, purely for blend diversity against GBDT. This is a
   classic recsys-challenge move and not in our list.
5. **Constraint-aware training tricks named in the title ("under constraints")**: distillation of a big ensemble into
   one model. This only matters if Phase 2 enforces a compute budget. It is not an AUC gain for Phase 1.

## Sources
- https://techarena-ireland.hackathon.com (challenge landing page)
- https://huawei.agorize.com/ (no 2026 Ireland listing)
- https://huaweiireland.teamtailor.com/jobs/7730755-2026-principal-personalization-and-recommendation-researcher-permanent/
