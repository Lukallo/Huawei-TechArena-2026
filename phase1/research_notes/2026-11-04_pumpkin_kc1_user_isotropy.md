# Kill check 1 (Pumpkin, 4 Nov 2026 17:45 UTC): are warm users' taste directions multimodal?

**Verdict: NO. Warm users' taste directions are indistinguishable from uniform on S^7, exactly like the item vectors (R33).**
Consequence: the latent-bandit prototype posterior (research_papers/S_bwd_latent_bandits_discrete_user_posterior.md), mixture-of-vMF
user priors and any "which archetype am I" lane are dead; the population prior for a 0–2-click user is isotropic, so the Bayes
posterior direction is ∝ the (skip-aware) click sum and only the prior CONCENTRATION (κ(n), lane A3) is a free knob.

Setup (`research_notes/pumpkin/kc1_user_geom.py`, run on the release data `techarena_data_npz.zip` + `sphfit_c1737936000_k24_r172.npy`, 11 s):
skip-aware Rocchio taste Q_u = mean(clicked unit vectors) − 0.8·ns/(ns+50)·mean(skipped unit vectors) from ALL train rows,
normalised; compared with an i.i.d. uniform null of the same size.

| user set | n | mean resultant length (null) | PC variance shares | excess kurtosis per PC (uniform = −0.6) | k-means inertia ratio users/null, k=4/8/16/32/64 | median NN dist (null) |
|---|---|---|---|---|---|---|
| top-20 % by clicks (≥12) | 10,891 | 0.0068 (0.0109) | 0.133 … 0.119 | −0.66 … −0.56 | 0.999 / 0.995 / 1.002 / 0.998 / 0.997 | 0.364 (0.365) |
| ≥40 clicks | 1,024 | 0.0401 (0.0396) | 0.141 … 0.108 | −0.82 … −0.47 | 0.993 / 1.000 / 1.002 / 0.984 / 0.997 | 0.470 (0.476) |

Reading: an archetype structure with K clusters would give inertia ratios well below 1 (estimation noise pushes the ratio UP,
so the test is conservative), positive kurtosis along the cluster axes, and a smaller NN distance. None is present.
