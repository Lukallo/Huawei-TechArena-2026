# RecSim: A Configurable Simulation Platform for Recommender Systems
- **Authors / venue / year:** Eugene Ie, Chih-wei Hsu, Martin Mladenov, Vihan Jain, Sanmit Narvekar, Jing Wang, Rui Wu, Craig Boutilier (Google) / arXiv 1909.04847 / 2019
- **URL:** https://arxiv.org/abs/1909.04847
- **Topic lane:** 2 slate/exposure
- **Licence / PDF stored:** link only

## 3-line takeaway
1. User u has interest vector u ∈ [-1,1]^|T|, documents have topic vectors d ∈ [0,1]^|T| (often one-hot) plus latent quality L_d ~ N(μ_topic, σ²); interest I(u,d) = u·d; choice models offered: multinomial logit (with a no-click/null item), exponentiated cascade, and "proportional" choice P(d) ∝ f(I(u,d)+L_d).
2. The "interest evolution" environment drifts interest toward/away from the consumed topic after each click; a per-session budget B_u ends the session (termination), so the number of events per user per day is itself informative about taste alignment.
3. The "long-term satisfaction" (chocolate vs kale) environment makes engagement depend on a latent satisfaction scalar that rises/falls with consumption — immediate CTR is boosted by "clickbait" items regardless of taste.

## Relevance to our problem
Defines the menu of click models a simulator author would pick from. Important for us: in RecSim the no-click option has a *fixed* utility (null item) and the cascade option implies position effects — we have no position info, so if the organiser used cascade we lose ~nothing by ignoring it, but if MNL, slate-sum normalisation is the right functional form. Also: the budget/termination mechanic means "how many events the user had today" and "time since last event" correlate with satisfaction — cheap features for thin users (they exist at the user's first event too, via the timestamp of the eval event relative to the day).

## Testable in ≤3 h on our features?
**yes.** How: (1) add "events so far today for this user", "events in last 1 h", "time-of-day of the event", and "gap since previous event" as GBDT columns (budget / session-end proxy); (2) one-hot topic analogy: use our KMeans cluster of the item as the "topic", and add "user's share of clicks in this topic" (already partially covered by exposure-group rate) plus "number of consecutive prior clicks in this topic" (satiation proxy, sign tells drift direction). Fit one LGBM bag and re-blend.

## Expected effect on global AUC and risk
+0.0000 to +0.0003; session/budget features help mainly the mid-history users, not the 0-event cold users. Risk: low; the satiation feature could be noise if the generator has no drift — check its gain in LGBM before keeping.
