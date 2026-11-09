# A Meta-Learning Perspective on Cold-Start Recommendations for Items

- **Authors / venue / year:** Manasi Vartak, Arvind Thiagarajan, Conrado Miranda, Jeshua Bratman, Hugo Larochelle / NeurIPS 2017
- **URL:** https://papers.nips.cc/paper/2017/hash/51e6d6e679953c6311757004d8cbbba9-Abstract.html
- **Found via:** simulator-inversion thread (ML / bandit / causal), level 1 (seed list item 3)
- **Topic lane:** 1 cold-start (amortised inference of the user model from a short history)

## 3-line takeaway
1. Each user is a "task"; the user is represented only by their item history V_j = {(t_m, e_mj)} of items *shown* to them with engagement e ∈ {0,1}; a learned function H(V_j) outputs the parameters of the user's scoring function — no free per-user embedding, so a user with 1–3 history items gets a fully-formed model.
2. Two amortisers: **LWA** (linear weight adaptation) computes two class representatives R_j⁰ = mean F(t) over non-engaged history items and R_j¹ = mean F(t) over engaged items (F = shared item encoder) and scores a new item by a linear classifier whose weights are a learned function of (R⁰, R¹) — in the simplest instantiation score = w₁·F(t)ᵀR¹ − w₀·F(t)ᵀR⁰ + b; **NLBA** keeps all weights shared and lets (R⁰, R¹) set the *biases* of every hidden unit (hypernetwork-style), which beat LWA by ~+1 % AUC on Twitter timeline and on MovieLens cold items.
3. They cap the history length and sample positives/negatives in a fixed ratio per task; the non-engaged (shown-but-not-clicked) representative R⁰ is as important as R¹ — the model is explicitly trained on the *difference* between what the user saw and what they engaged with.

## Relevance to our problem
This is the amortised, learned-prior version of the fMF/Golbandi interview idea and the direct template for the "taste regression from first clicks" lane: H(history) → user vector, trained across users, with the loss on *future* engagements. Two transferable details: (a) the negative representative R⁰ (mean vector of items shown to the user and not clicked) — our MNL posterior already conditions on the slate competitors within each clicked event, but the no-click events' slates are *not* in the vMF posterior (they only enter through the no-click logit); a cheap feature "candidate · mean(shown-not-clicked items)" over the user's past no-click events is cross-event and defined for 0-click users. Caveat: SLATE_EVIDENCE ruled out the *shown pool* as taste evidence (A2), so R⁰ is likely ≈ 0 here — which is itself the diagnostic that the organiser's sampler is taste-independent; (b) the learning-curve message: in their Twitter data the gain of LWA/NLBA over a non-adaptive baseline comes mostly from users with few history items, so the amortised prior pays off exactly on 1–4-click users.

## Testable in ≤3 h on GBDT + posterior-taste features?
**yes.** Recipe (amortised variant of the fMF lane): train a small MLP (or LightGBM, 8 outputs) H on warm users: inputs = R¹ (mean posterior vector of the first k clicked items, k≤4), R⁰ (mean vector of items shown-not-clicked in those first events), k, #no-click events, exposure-group one-hots of the first two clicks; target = mean vector of the user's clicks after the k-th (time-safe, pre-cutoff). Features for every row: candidate · H(history) and candidate · R⁰. Pre-test = held-out cosine vs the vMF posterior mean at k=1,2,3; ship only if ≥ +0.01 cosine. Validate half A / half B, cold slice and global.

## Expected effect on global AUC and risk
+0.00003 to +0.00015 global if the amortised map beats the vMF posterior (non-isotropic user prior); ≈0 otherwise. The R⁰ feature is probably ≈0 (A2) but costs 10 minutes and settles the question. Risk: low–moderate (new regression model; same inputs as A1 history cropping; selection on warm users). Shares the lane with fMF/Golbandi — one implementation covers all three.
