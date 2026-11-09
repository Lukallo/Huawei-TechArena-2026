# Skip evidence for thin users (Pumpkin, 4 Nov 2026 17:58 UTC): how much do unclicked items sharpen a 1–3-click user's direction?

**Verdict: almost nothing. The whole "no-click / unclicked items as taste evidence for thin users" family is CLOSED with numbers.**
Best skip weight λ ≈ 0.02 (per unclicked unit vector, relative to 1 per clicked) improves the cosine between the user's
direction and their FUTURE clicks by only +0.001 (0.3659 → 0.3671 at k=1; +0.0014 at k=2; +0.0014 at k=3); λ ≥ 0.10 hurts.
No-click slates and same-slate skips carry the same tiny value. The shipped flat w = 0.029 and PSKIP (p_tj ≈ 0.04) sit on the
flat optimum, so neither a per-n skip weight nor a per-user c_u coupling can move the thin cohort. Thin users also have few
no-click slates in the log before their k-th click (mean 0.5 / 1.0 / 1.5 at k = 1 / 2 / 3), so there is little to weight.

Setup (`research_notes/pumpkin/kc4_skip_weight_by_n.py`, release data + `sphfit_c1737936000_k24_r172.npy`, 6 s): users with
≥ k+3 clicked events in train, events in time order; direction = Σ v_clicked − λ·Σ v_skipped over all events up to and
including the k-th clicked event (skips split into same-slate and no-click-slate); target = Σ v of all later clicks; mean cosine.

| k | users | λ=0 | λ=0.02 | λ=0.04 | λ=0.10 | λ=0.25 |
|---|---|---|---|---|---|---|
| 1 | 32,715 | 0.3659 | **0.3671** | 0.3665 | 0.3552 | 0.2961 |
| 2 | 28,049 | 0.4624 | **0.4638** | 0.4632 | 0.4507 | 0.3826 |
| 3 | 24,129 | 0.5200 | **0.5214** | 0.5208 | 0.5088 | 0.4406 |
(λ applied to both skip kinds equally; applying it only to no-click-slate skips with same-slate 0.04 gives the same +0.001.)

Consistent with the choice-model derivation (research_papers/S_mnl_zero_to_two_click_posterior_direct_answers.md): under a
stationary uniform sampler the Fisher information of a no-click slate is ~1/15–1/20 of a click's and points in a random direction.
