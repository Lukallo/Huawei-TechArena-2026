# Open-source recommender simulators: data-generating formulas vs. target dataset signature

Target signature, for reference: 10-item slate per event; at most one click; 37% of events have no click; history is the last 20 clicks; item taste vectors are uniform unit vectors on S^7 (8-D) with no item bias; user taste is static over about 3 weeks; previously clicked items are re-clicked about 2x more than taste predicts; no time-of-day effect; slates only weakly related to taste and similar over time for the same user; 2-week warm-up.

## Q1. Which simulators model users and items as vectors (unit-norm or on a sphere), and what dimensions do they default to?

### Takeaway
Only SARDINE L2-normalises item and user vectors to unit norm. Even there the vectors are sparse and non-negative (2–3 active topics out of 10), not uniform on a sphere. RecSim uses 20-D one-hot or uniform[-1,1] vectors, RecSim NG uses Gaussian or GMM vectors in "num_topics" dimensions, RecoGym uses N(0,1) in K=5, and T-RECS uses binary vectors in 1000 dimensions. No simulator I checked defaults to 8 dimensions or samples isotropically on a hypersphere.

### Cited Findings
- **RecSim interest_evolution** (`NUM_FEATURES = 20`, used for both documents and users):
  - The default `UtilityModelVideoSampler` gives each document a one-hot feature vector for a cluster drawn uniformly from 0–19.
  - The alternative `IEvVideoSampler` draws features uniformly from [-1, 1].
  - User interests are drawn uniformly from [-1, 1]^20. None of these vectors is normalised.
  - Each document also has a quality value ~ N(mean_by_cluster, var 0.1). There are 14 "trashy" clusters with means from -3 to 0 and 6 "nutritious" clusters with means from 0 to 3, so items do carry a per-item quality term.
  - Source: [recsim/environments/interest_evolution.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/interest_evolution.py)
- **RecSim interest_exploration** uses no vectors. Users have a lognormal topic_affinity per topic, and documents have a cluster_id plus a lognormal quality. Defaults:
  - topic_distribution = (.2, .8)
  - user types = (0.3, 0.7)
  - Source: [interest_exploration.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/interest_exploration.py)
- **RecSim long_term_satisfaction:** each document has a single scalar "clickbaitiness" ~ U[0,1]. There is no taste vector. — [long_term_satisfaction.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/long_term_satisfaction.py)
- **RecSim NG ecosystem_simulation:**
  - User interests are sampled from a Gaussian mixture (`GMMVector`) centred on provider means, with mixture logits -log(1+||mean||) and default `user_stddev = 20.5`.
  - The dimension is `num_topics`, set in the config.
  - Source: [ecosystem_simulation/user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/ecosystem_simulation/user.py)
- **RecSim NG recsys_partially_observable_rl corpus:**
  - Document features are N(one_hot(topic), 0.7) with the topic drawn uniformly.
  - Quality is N(topic mean, 0.1). The first 70% of topics are "trashy" with means in [-1, 0], and the rest have means in [0, 1].
  - Nothing is normalised.
  - User interests start from a scaled Gaussian state model with scale 1.
  - Sources: [corpus.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/recsys_partially_observable_rl/corpus.py), [user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/recsys_partially_observable_rl/user.py)
- **RecSim NG latent_variable_model_learning:** user intents come from a uniform GMM whose component means are one-hot (`tf.eye`), with variance 0.1. — [latent_variable_model_learning/user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/latent_variable_model_learning/user.py)
- **RecoGym reco_env_v1:**
  - K = 5. User omega ~ N(0, sigma_omega_initial=1)^K. Product Gamma ~ N(0,1)^(P×K).
  - There is a per-product bias mu_organic ~ N(0, 3²), which is used as mu_bandit by default.
  - `normalize_beta=False` by default. When it is set, the bandit item vectors (beta) are L2-normalised row-wise.
  - Source: [reco_env_v1.py](https://raw.githubusercontent.com/criteo-research/reco-gym/master/recogym/envs/reco_env_v1.py)
- **SARDINE:**
  - Items have n_T = 10 topics and the embedding dimension equals the topic count.
  - Each item covers 2 or 3 topics chosen uniformly without replacement. Active components are drawn from U[0,1], the others are 0, and the vector is L2-normalised to unit norm.
  - Users are built the same way but cover 3–5 topics. A new user is sampled per session.
  - There are n_I = 1000 items for SlateTopK and 10 for SlateRerank. The Webtoon variant has 669 items and 16 topics.
  - Source: [SARDINE arXiv HTML](https://arxiv.org/html/2311.16586v2)
- **T-RECS ContentFiltering defaults:**
  - 100 users, 1250 items, 1000 attributes.
  - Item attributes are Binomial(1, 0.5), i.e. binary.
  - The system's user profiles start at zero and are learned with non-negative least squares.
  - Source: [trecs/models/content.py](https://raw.githubusercontent.com/elucherini/t-recs/main/trecs/models/content.py)
- **KuaiSim:** there are no synthetic latent vectors. The user response model is trained on preprocessed KuaiRand logs (user and item metadata plus multi-behaviour flags). — [KuaiSim GitHub](https://github.com/Applied-Machine-Learning-Lab/KuaiSim), [arXiv 2309.12645](https://arxiv.org/abs/2309.12645v2)
- **Unit-sphere example from fairness work:** a study of stereotyping in collaborative filtering simulates items as 64-D vectors sampled uniformly from the unit sphere and normalises user vectors too. This is the closest geometric match I found, but it is not a slate or click simulator. — [arXiv 2106.12622](https://arxiv.org/pdf/2106.12622)

### Inferences
- The target's isotropic, bias-free, 8-D unit-sphere items are generated as normalize(N(0, I_8)). That is a hand-rolled generator, not a default from any of these packages.
- SARDINE's unit-norm vectors are sparse and non-negative, so they cluster in one orthant. A per-dimension check would separate them easily from uniform-on-sphere vectors.
- RecSim's and RecSim NG's per-item quality terms contradict the "no per-item bias" finding.
- RecoGym's mu bias, N(0, 9), would be very visible in the data, and that also contradicts the signature.

### Gaps
- I did not check MARS-Gym, RL4RS or Virtual Taobao source code. From the literature, RL4RS and Virtual Taobao are trained on real logs (Taobao for Virtual Taobao, NetEase for RL4RS) rather than using spherical latent vectors, but I have not cited that here.
- I found no default slate_size or num_candidates in RecSim's environment files. Both are passed in through env_config.

## Q2. What is the exact click/choice model in each?

### Takeaway
The closest primitive to the target is the RecSim NG `MultinomialLogitChoiceModel`. It is a softmax over slate logits with a separate `nochoice_logits` value appended as the last category, and an optional linear positional bias. RecSim's original MNL also has a `no_click_mass` logit. SARDINE and RecoGym use independent Bernoulli clicks, which allow several clicks per slate, so they contradict the "at most one click" property.

### Cited Findings
- **RecSim `MultinomialLogitChoiceModel`:**
  - p(i) = exp(s_i) / (Σ_j exp(s_j) + exp(no_click_mass)).
  - `no_click_mass` defaults to -inf, which means no no-click option. The interest_exploration environment sets it to 5.
  - Source: [recsim/choice_model.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/choice_model.py), [interest_exploration.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/interest_exploration.py)
- **RecSim `MultinomialProportionalChoiceModel`:**
  - p(i) = (s_i − min_normalizer) / Σ_j (s_j − min_normalizer).
  - The no-click term is (no_click_mass − min_normalizer), with no_click_mass defaulting to 0.
  - Source: [choice_model.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/choice_model.py)
- **RecSim cascade models:**
  - p(i) = a·c·f(s_i)·Π_{j<i}(1 − a·c·f(s_j)), where a = attention_prob (default 1.0) and c = score_scaling (required).
  - f is exp for ExponentialCascade and s − min_normalizer for ProportionalCascade.
  - P(no click) = Π_j(1 − a·c·f(s_j)).
  - Source: [choice_model.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/choice_model.py)
- **RecSim interest_evolution:**
  - Score is dot(user_interests, doc_features).
  - The environment uses MultinomialProportionalChoiceModel with min_normalizer = -1.0 and no_click_mass = 1.0. The sampler also sets attention_prob = 0.65 and score_scaling = 0.05.
  - Source: [interest_evolution.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/interest_evolution.py)
- **RecSim interest_exploration:** score = topic_affinity[cluster] + quality, passed through MNL with no_click_mass = 5. — [interest_exploration.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/interest_exploration.py)
- **RecSim long_term_satisfaction:** this is not a choice model. score_document returns 1 and selected_index = 0 is always chosen. — [long_term_satisfaction.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/long_term_satisfaction.py)
- **RecSim NG `MultinomialLogitChoiceModel`:**
  - It samples Categorical(logits = [slate_logits + positional_bias·i for i = 0..n−1, nochoice_logits]). Index n means no choice.
  - positional_bias defaults to -0.0. nochoice_logits has no default.
  - `IteratedMultinomialLogitChoiceModel` samples several items without replacement by setting chosen logits to -inf.
  - Source: [recsim_ng selectors.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/entities/choice_models/selectors.py)
- **RecSim NG applications:**
  - ecosystem_simulation: affinity is negative Euclidean distance + 2.0; utility ~ N(similarity, 1.0); no-choice logit is -inf, so there is always a choice. — [ecosystem user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/ecosystem_simulation/user.py)
  - recsys_partially_observable_rl: negative Euclidean distance + 2.0, with no_click_mass default 0. — [user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/recsys_partially_observable_rl/user.py)
  - latent_variable_model_learning: logits = scores + 2.0 + satisfaction, with the no-choice logit = 0. — [user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/latent_variable_model_learning/user.py)
- **RecoGym:**
  - CTR = sig(5·sig(2·sig(0.3·x) − 2) − 6), where x = beta·omega + mu_bandit. The click is Bernoulli(CTR) on a single recommended item.
  - Organic views are a softmax over all products of Gamma·omega + mu_organic.
  - Source: [reco_env_v1.py](https://raw.githubusercontent.com/criteo-research/reco-gym/master/recogym/envs/reco_env_v1.py)
- **SARDINE:**
  - rel = e_iᵀe_u (dot product, equal to cosine since both are unit-norm).
  - Attractiveness A = α·σ(λ(rel − μ)), with defaults λ = 100, μ = 0.65, α = 1. SlateRerank uses λ = 5 and μ = 0.30.
  - Position-based model: P(click at rank r) = A·ε^(r−1) with ε = 0.85, drawn as a Bernoulli per slot. Several clicks per slate are therefore possible.
  - Source: [SARDINE arXiv HTML](https://arxiv.org/html/2311.16586v2)
- **slate-rl (small GitHub project):**
  - Conditional logit with a no-click bias. Item logit = affinity − position_decay·rank − fatigue_weight·fatigue·sim_to_recent.
  - Affinities are learned with SASRec on ML-1M. Slate size is 5 out of 100 candidates.
  - The README does not give parameter values.
  - Source: [github.com/RonitMathur10/slate-rl](https://github.com/RonitMathur10/slate-rl)

### Inferences
- The target is consistent with p(i) ∝ exp(β·uᵀv_i + γ·1[i in history]) and p(none) ∝ exp(c), restricted to the 10 slate items plus no-click. This is the RecSim NG MNL with `nochoice_logits = c`.
- With uniform 8-D unit vectors, uᵀv has mean 0 and variance 1/8 (sd about 0.354). β and c can then be fitted against the 37% no-click rate: with a mean-zero logit, 10·E[exp(βx)] ≈ e^c · 0.63/0.37.
- A no-click *mass* of 1.0 under RecSim's proportional model, or 5 under RecSim's MNL, would only match after rescaling the scores. No default reproduces 37% out of the box (this is not verified by simulation).
- The ~2x re-click lift corresponds to an additive logit bonus of about ln 2 ≈ 0.69 for items already in the history, if repeat clicks are modelled as a constant multiplicative boost.

### Gaps
- I did not find documented MNL temperatures or default slate sizes in RecSim configs.
- I did not verify the Accordion click model. The paper is closed access: McInerney et al., RecSys '21, pp. 102–113 ([OpenAlex record](https://api.openalex.org/works/doi:10.1145%2F3460231.3474259)).

## Q3. Do any include repeat consumption, boredom/satiation, or user-state dynamics?

### Takeaway
Several have state dynamics, but none implements a positive repeat-click bonus like the target's 2x lift. The dynamics are mostly interest drift toward or away from consumed items, time budgets, or boredom, which suppresses repeated topics. The target shows static taste and a positive repeat effect, which contradicts most of these defaults.

### Cited Findings
- **RecSim interest_evolution:**
  - After a click, alpha = 0.3 − 0.3·|interest| and update = alpha·doc_features·(doc_features − interests).
  - The update is added with probability dot((interests + 1)/2, doc_features) and subtracted otherwise, then interests are clipped to [-1, 1].
  - Time budget starts at 200. Each click costs the watch time and refunds 0.265·watch_time·quality. A non-click costs 0.5.
  - Source: [interest_evolution.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/interest_evolution.py)
- **RecSim long_term_satisfaction:**
  - Net positive exposure: NPE_{t+1} = 0.7·NPE_t − 2(c − 0.5) + N(0, 0.05).
  - Satisfaction = σ(0.01·NPE).
  - Engagement is lognormal with mean (5c + 4(1−c))·SAT.
  - Source: [long_term_satisfaction.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/long_term_satisfaction.py)
- **RecSim NG:**
  - recsys_partially_observable_rl: interests move by 0.1·quality·(doc − interest), squashed to ±2·max_affinity with max_affinity = 10. — [user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/recsys_partially_observable_rl/user.py)
  - ecosystem_simulation: interest_step_size = 0, so interests are static by default. — [ecosystem user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/ecosystem_simulation/user.py)
  - latent_variable_model_learning: satisfaction_{t+1} ~ N(0.8·sat_t + (max slate utility_t − max slate utility_{t−1}), 0.01), with initial satisfaction 5. — [user.py](https://raw.githubusercontent.com/google-research/recsim_ng/master/recsim_ng/applications/latent_variable_model_learning/user.py)
- **RecoGym:**
  - The user drifts as omega ~ N(omega, 0.1·Δt) during organic steps.
  - A 3-state Markov chain switches between organic, bandit and leave.
  - Source: [reco_env_v1.py](https://raw.githubusercontent.com/criteo-research/reco-gym/master/recogym/envs/reco_env_v1.py)
- **SARDINE boredom:**
  - Among the clicks in the last t_b = 5 steps (at most n_b = 10 items), if more than τ_b = 5 share a main topic, the user is bored.
  - In the temporary variant, that topic's user component is zeroed for t_b steps. In the churn-and-return variant, the whole embedding is zeroed.
  - Clicked-item influence: e_u ← ω·e_u + (1−ω)·mean(clicked embeddings), with ω = 0.95 in the influence environments and 1.0 otherwise.
  - Source: [SARDINE arXiv HTML](https://arxiv.org/html/2311.16586v2)
- **slate-rl:**
  - Fatigue grows with similarity to recent consumption and reduces the logit.
  - Leave probability = σ(a − b·satisfaction + c·fatigue).
  - "Repeat" appears only as a reward penalty.
  - Source: [slate-rl](https://github.com/RonitMathur10/slate-rl)

### Inferences
- Static taste over 3 weeks matches RecSim NG ecosystem_simulation (step size 0) and SARDINE with ω = 1, but not RecSim interest_evolution or RecoGym, which drift by default.
- A positive repeat effect, combined with a 20-click history that the generator itself reads, suggests a custom "familiarity" term, for example a logit bonus for items in the last 20 clicks. That would also explain the 2-week warm-up: the generator had to fill the history buffer before logging started.

### Gaps
- I found no open-source simulator with an explicit positive re-consumption bonus. That literature (e.g. Anderson et al. on repeat consumption) was out of scope for the fetches I made.

## Q4. How do they generate slates and candidates? Are there synthetic CTR competition datasets with a documented generator?

### Takeaway
Simulators expect an agent to supply the slate. Their logged-data protocols are random, oracle mixtures, or reverse oracle. The target's "weakly taste-related, user-persistent slates" look like a noisy or stale recommender, or a per-user fixed candidate pool. I found no public Huawei or Kaggle CTR competition with a documented spherical-MNL generator.

### Cited Findings
- **RecSim:** a document sampler draws candidates (num_candidates comes from env_config) and the agent picks slate_size of them. — [interest_evolution.py](https://raw.githubusercontent.com/google-research/recsim/master/recsim/environments/interest_evolution.py)
- **SARDINE logged data:**
  - The initial slate is random.
  - Pretraining logs use a per-slot 50/50 mix of a random item and the Greedy Oracle's item.
  - SlateRerank logs use a "reverse oracle" that orders items by increasing relevance.
  - Source: [SARDINE arXiv HTML](https://arxiv.org/html/2311.16586v2)
- **slate-rl:** the slate is 5 items picked from 100 retrieved candidates. — [slate-rl](https://github.com/RonitMathur10/slate-rl)
- **Synthetic MNL-based generator:** Camacho (arXiv 2212.14350) builds synthetic recommender datasets by statistical sampling, with a multinomial logit model for latent preferences and a fuzzy inference system. It is not sphere-based. — [arXiv 2212.14350](https://arxiv.org/abs/2212.14350)
- **Real slate logs:** the FINN.no Slates dataset logs every shown slate, the clicked item, and no-clicks. It is real data, not a generator. — [arXiv 2111.03340](https://arxiv.org/pdf/2111.03340)
- **Huawei:** searches found 2026 TechArena listings (Munich, France, Nuremberg) and a 2022 Ireland TechArena on cross-domain recommendation. None documented a CTR synthetic generator. — [Agorize 2026 Munich](https://huawei.agorize.com/en/challenges/2026-munich-tech-arena/agreements?lang=en), [TechArena Ireland 2022](https://www.bemyapp.com/events/techarena-ireland-2022.html)

### Inferences
- No surveyed simulator reproduces the full signature with its defaults. The best-fitting reconstruction is a custom script:
  - u, v ~ normalize(N(0, I_8));
  - slate drawn from a user-specific, slowly varying pool, weakly related to taste;
  - p(i) = softmax over [β·uᵀv_i + γ·1(i in last-20 clicks), c] with no time effect;
  - 2 weeks of burn-in to fill the history.
- The RecSim NG MNL with `nochoice_logits` is the off-the-shelf component that implements this choice rule exactly.

### Gaps
- I did not inspect the MARS-Gym, RL4RS or Virtual Taobao candidate-generation code.
- I found no public documentation of the competition's generator.
