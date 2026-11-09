# R15 — Which simulator generated the TechArena CTR data? (web research only, 2026-11-03)

Scope: web search plus reading public code and docs. No code was downloaded or run.

## Verdict

**No public simulator matches the fingerprint.** The data is almost certainly a **custom generator written by the organisers**. Its choice layer is very close to **RecSim / RecSim NG's `MultinomialLogitChoiceModel` with a per-user `nochoice_logits`**. Its embedding layer (unit-normalised vectors, small number of topics) resembles **SARDINE's**, but SARDINE's click model does not fit.

Confidence:
- "RecSim-family MNL choice layer, custom everything else": about 60%.
- "unmodified off-the-shelf simulator": below 5%.

No organiser statement about how the data was generated was found:
- The [hackathon page](https://techarena-ireland.hackathon.com/) gives only the challenge title, "Competing in the Intelligent Marketplace: Generative Sequential Recommendation Under Constraints", and says multiple agents compete for attention.
- Public team repos ([1](https://github.com/Engr-Riaz-Ahmad-Butt/techarena-ctr-prediction), [2](https://github.com/abraham0-alt/Huawei_test-run), [3](https://github.com/Ife-Ojo/Huawei-CTR-Shared-Baseline)) give only the format: 10 candidates per event, at most one click, pooled AUC, a `warm-up history` concept, and 529,390 eval rows / 52,939 events. None says how the data was generated.
- Hint: "multiple agents compete for attention" is the framing of RecSim NG's `ecosystem_simulation`. The organisers likely know RecSim NG. The onsite phase may run multiple recommenders inside the same generator.

## Candidate-by-candidate

| Simulator | Unit-sphere vectors | MNL + no-click + per-user propensity | Group-mixture exposure | Repeat bonus | Warm-up | Time blocks | Verdict |
|---|---|---|---|---|---|---|---|
| **RecSim** `interest_evolution` ([env](https://github.com/google-research/recsim/blob/master/recsim/environments/interest_evolution.py), [choice_model.py](https://github.com/google-research/recsim/blob/master/recsim/choice_model.py)) | No. Interests are U[-1,1]^20 and docs are one-hot over 20 clusters | Partial. `MultinomialLogitChoiceModel`: p_i = exp(s_i) / (sum_j exp(s_j) + exp(no_click_mass)). The env actually uses `MultinomialProportionalChoiceModel` with no_click_mass=1.0, the same for every user | Partial. 20 clusters with uniform `randint(0,20)` | No | No | No | Choice family only. 20 clusters matches our ~20 groups |
| **RecSim NG** `recsys_partially_observable_rl/user.py` ([src](https://github.com/google-research/recsim_ng/blob/master/recsim_ng/applications/recsys_partially_observable_rl/user.py)), `entities/choice_models/selectors.py` ([src](https://github.com/google-research/recsim_ng/blob/master/recsim_ng/entities/choice_models/selectors.py)) | No. Gaussian interests and `negative_euclidean` affinity +2.0. A `dot` / cosine affinity exists in `affinities.py` | **Yes, structurally.** `MultinomialLogitChoiceModel(batch_shape, nochoice_logits[num_users], positional_bias=-0.0)` takes a per-user no-click logit, and the default positional bias is 0, i.e. no position effect, as we observe | No | No | No | No | **Best match for the choice layer** |
| **RecSim NG** `ecosystem_simulation` ([user](https://github.com/google-research/recsim_ng/blob/master/recsim_ng/applications/ecosystem_simulation/user.py), [corpus](https://github.com/google-research/recsim_ng/blob/master/recsim_ng/applications/ecosystem_simulation/corpus.py)) | No. Users come from a GMM over provider means, std 20.5 | MNL, but nochoice = -inf (always clicks) | **Yes in spirit.** Docs come from a mixture over providers with logits gamma*log(1+click_count), gamma=2, decay 0.96: a popularity floor plus click-driven mixture | No | No | No | Exposure resembles ours, but ours is static. "Marketplace / agents compete" framing |
| **SARDINE** ([repo](https://github.com/naver/sardine), `sardine/simulator.py`; [paper](https://arxiv.org/abs/2311.16586)) | **Yes.** User and item embeddings are L2-normalised; a user has 3-5 topics, an item 2-3 | No. Independent Bernoulli per slot with PBM position bias; multi-click is possible | No. Uniform initial slate | No (boredom instead) | No | No | Embedding layer similar; click model contradicts ours |
| **RecoGym** (Criteo, [repo](https://github.com/criteo-research/reco-gym)) | No | No. Single-item bandit plus organic sessions | No | No | Organic sessions resemble warm-up | No | No |
| **KuaiSim** ([repo](https://github.com/Applied-Machine-Learning-Lab/KuaiSim), [paper](https://arxiv.org/abs/2309.12645)) | No. Learned from KuaiRand logs | No. Per-behaviour BCE heads | No | No | No | Leave/retention module | No |
| Virtual-Taobao, RL4RS, MARS-Gym | GAN or real logs | No | No | No | No | No | No |
| Huawei / Noah's Ark (FuxiCTR, RecBole, others) | No public slate generator found | | | | | | No |
| arXiv 2212.14350 (MNL synthetic RS data) | No | MNL, but no slates | No | No | No | No | No |

Notable differences from every candidate:
- None of them has a repeat bonus, warm-up clicks, or a 6-hour time-block / weekend context. These are organiser additions.
- Our beta ≈ 6.8 on a cosine score works out the same as SARDINE's `slope` on the normalised score, or RecSim's `score_scaling`.

## Mechanisms these simulators have that the fingerprint does not mention, with proposed columns

All columns are strict-past and computable per event from the user's history, slates and timestamps.

1. **Interest evolution after consumption.** RecSim: interest += alpha * f * (f - interest), with alpha = 0.3 - 0.3|x|. RecSim NG: step 0.1 * quality * (doc - interest), passed through a sigmoid squash. SARDINE: u = omega*u + (1-omega)*clicked, then renormalised.
   - We reported "no taste drift". A slow drift averaged over many users can still hide.
   - Columns:
     - `cos(item, EWMA of last-k clicked item vectors)` with half-lives of 3, 10 and 30 clicks, minus the static user-vector cosine.
     - `cos(item, mean of clicks in the last 6h block)` vs `cos(item, warm-up mean)`.
     - Drift magnitude: `||mean(last10) - mean(first10)||`.
2. **Document quality term.** RecSim: cluster-mean quality spaced from -3 to 3, plus N(0, 0.1). Quality enters the budget and the step size, not the click score directly.
   - Columns:
     - Item-level residual intercept: clicks minus expected clicks under the beta*u.v + MNL model, shrunk by exposure.
     - Group-level version of the same residual.
     - Already partly covered if the item intercept is in the model. Check that an item/group bias beyond u.v is non-zero.
3. **Time budget and session termination.** RecSim: budget 200, minus watch time, plus 0.9/3.4 * quality; step penalty 0.5 on no-click. KuaiSim: patience decays with each interaction until the user leaves.
   - Possible observable signature: within-session position predicts the no-click rate.
   - Columns:
     - `events_since_session_start`, where a session is a gap of more than N minutes.
     - `minutes_since_prev_event`.
     - `n_noclick_in_last_5_events`.
     - `clicks_in_current_session`.
     - `session_length_so_far`.
     - Cumulative "quality" consumed this session (sum of item residual intercepts of the session's clicks).
4. **Boredom / fatigue (SARDINE).** A topic becomes bored once it has at least `boredom_thresh` clicks within `boredom_moving_window`. While bored, that topic's embedding component is zeroed for a timeout, or the whole embedding is zeroed under the `user_car` mode.
   - This is the opposite sign of our repeat bonus, at the group level. It could coexist: a bonus for the same item and a penalty for the same group in a short window.
   - Columns:
     - `n_clicks_same_group_in_last_{3,5,10}_clicks`.
     - `steps_since_last_click_in_group`.
     - Indicator that the group count is at least a threshold (try 2, 3, 4).
     - `same_group_as_previous_click`.
     - `item_clicked_in_last_k` split by recency (k = 1, 2-5, 6-20). This tests whether the repeat bonus is flat over the 20-click window or decays.
5. **Position bias.** The RecSim NG `positional_bias` default is 0. SARDINE uses PBM `click_prop**pos`. We already measured none.
   - Column: keep `slot_index` as a guard feature only.
6. **Diversity penalty (SARDINE).** If at least `diversity_threshold` slate items share a topic, attractiveness is divided by `diversity_penalty`. A slate-context effect.
   - Columns:
     - `n_items_in_slate_same_group_as_this_item`.
     - Max group count in the slate.
     - Slate entropy over groups.
     - Under MNL, the slate log-sum-exp of beta*u.v; this is already implicit if the model is slate-aware.
7. **Click-driven exposure feedback (RecSim NG ecosystem).** The mixture weight is proportional to (1 + discounted provider clicks)^gamma, decay 0.96.
   - Our pseudo-count 36 + 8.8 × warm-up clicks may be this law frozen at the warm-up.
   - Columns:
     - The user's group share in the current slate minus the share implied by warm-up only. A non-zero value means exposure is updated by logged-period clicks.
     - The group exposure share predicted by a discounted (0.96 per event) click count vs a static count. Compare which one predicts slate composition.
8. **Latent satisfaction / net positive exposure (RecSim long_term_satisfaction).** NPE_{t+1} = 0.7·NPE_t ± 2(clickbait - 0.5) + N(0, 0.05). Satisfaction = sigmoid(0.01·NPE). It scales engagement, not the click.
   - Low prior. Column: EWMA (0.7) of residual-intercept signs of recent clicks, interacted with the no-click propensity.
9. **Utility noise (RecSim NG `utility_stddev`) and per-user temperature.** Per-user beta variance would make some users "sharper".
   - Columns:
     - Per-user historical mean of beta*u.v of the clicked item minus the slate mean, i.e. realised sharpness, shrunk.
     - Its interaction with the item cosine.

## Highest-value next checks (cheap)
- Recency profile of the repeat bonus (mechanism 4). Is it flat, or decaying over the last 20 clicks?
- Same-group short-window fatigue (mechanism 4).
- Session-position effect on no-click (mechanism 3).
- Whether slate group shares follow a discounted click count rather than the static warm-up mixture (mechanism 7).

These four are the mechanisms most likely to have been carried over from a RecSim-style template that our fingerprint has not tested.

## Sources
- RecSim choice models: https://github.com/google-research/recsim/blob/master/recsim/choice_model.py
- RecSim interest_evolution: https://github.com/google-research/recsim/blob/master/recsim/environments/interest_evolution.py
- RecSim long_term_satisfaction: https://github.com/google-research/recsim/blob/master/recsim/environments/long_term_satisfaction.py
- RecSim NG selectors: https://github.com/google-research/recsim_ng/blob/master/recsim_ng/entities/choice_models/selectors.py
- RecSim NG affinities: https://github.com/google-research/recsim_ng/blob/master/recsim_ng/entities/choice_models/affinities.py
- RecSim NG POMDP user: https://github.com/google-research/recsim_ng/blob/master/recsim_ng/applications/recsys_partially_observable_rl/user.py
- RecSim NG ecosystem user/corpus: https://github.com/google-research/recsim_ng/tree/master/recsim_ng/applications/ecosystem_simulation
- SARDINE: https://github.com/naver/sardine (sardine/simulator.py), https://arxiv.org/abs/2311.16586
- KuaiSim: https://github.com/Applied-Machine-Learning-Lab/KuaiSim, https://arxiv.org/abs/2309.12645
- RecoGym: https://github.com/criteo-research/reco-gym
- MNL synthetic RS data: https://arxiv.org/abs/2212.14350
- Competition: https://techarena-ireland.hackathon.com/ and team repos https://github.com/Engr-Riaz-Ahmad-Butt/techarena-ctr-prediction, https://github.com/abraham0-alt/Huawei_test-run, https://github.com/Ife-Ojo/Huawei-CTR-Shared-Baseline

## magpie follow-up (3 Nov ~10:30 UTC): mapping the proposals to the record, and the one new test
- 1 interest drift = R6 (recency centroid lost by +0.009..+0.16 NLL); 2 item quality = R1 (real, priced by combo9); 3 time
  budget / session = R1 (has-click flat by gap, residual autocorr = twin); 5 in-slate same-group = box2 R14 (running);
  6 click-fed exposure = Q32/Q33 (near-dead); 8 per-user sharpness = Q7/J40f (dead); repeat recency split = R1 (real
  decay 0.324 -> 0.269 by history rank, the twin reproduces it).
- **4 SARDINE boredom, tested** (`tools/loop/mg_r15_pretest.py`, block `work_c5/r15_block.txt`, BASE=combo9): K20 exposure
  groups; same-group counts among the last 1/3/5/10 clicks, fractions, steps since the last same-group click, and the
  contrast vs the user's long-run group click share. Direct read: within each long-run share bin, candidates in the
  LAST click's group have HIGHER CTR (0.062 vs 0.048, 0.072 vs 0.061, 0.082 vs 0.073, 0.100 vs 0.088), so there is no
  boredom penalty. Recency and taste agree. Standalone within: frac5 0.564, long-run share 0.572, contrast 0.514.
  Residual over combo9: all 10 cols R250 -0.00003 (2/4), R500 -0.00008 (1/4); long-run share alone -0.00006 / -0.00010. DEAD.
