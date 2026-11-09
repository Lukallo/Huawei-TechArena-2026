# External research, round 5 (30 Oct 2026)

Goal as updated on 30 Oct: **+0.0028 public AUC (0.827633 to the 0.830441 top-15 line) by 4 Nov**, from outside sources.
Notes with every link are in `research_notes/Round 5 outside research/` (01–05), with the two diagnostic scripts
(`r5_eiv.py`, `r5_split.py`).

## Verdict

**I did not find an outside lever with a credible path to +0.0028.**
- The **generator source** is not public. In the opening webinar the organisers said they "cannot reveal" what is behind the
  users and items. The speaker's GitHub (`GFiz`) has an ad-auction RL gym, which is not this generator. The closest
  public form is RecSim's MNL with a `no_click_mass` logit. (01)
- **No team above us has public material.** Every public repo found (ATU 0.818, Ife-Ojo 0.810, Riaz 0.809, others at
  starter level) is below us. They use ideas we already have. (02)
- **Estimation theory** gives nothing new. The rank is known, so nuclear norm adds nothing. With a uniform prior on S⁷ there
  is no James-Stein shrinkage target, and the vMF MLE is admissible. The one Bayes-correct item left is anisotropic
  predictive integration (= H9, internal). (03)
- **The gap is in between-event level and estimation precision.** Global AUC is about 99.998% cross-event pairs
  (within-event pairs are 9 per positive out of about 496k negatives). Our twin puts the estimation headroom at +0.09
  (items cost 0.039 and users 0.048 within-event). The 0.832–0.833 band reached in 36 h by nine teams is not explained by
  any public source. The most likely explanations are a privately shared recipe, cross-team blending (which the organisers
  police), or heavier GPU joint fits. (05)
- **Leak audit**: no data leak about the eval event exists that we don't already use. The design (first event after the
  cutoff, histories strictly before it) closes the later-slate leak. Leaderboard probing and cross-team blending are
  exploits or rule breaches, not leaks. Both are flagged, neither is recommended. (05)

## Ranked candidates (expected gain × P ÷ cost)

| # | Candidate | Mechanism | Why it might beat us here | Falsification test (≤30 min, VAL_DAY=4, K_SVD=14) | Eval-available / leak | E[gain] | P | Cost | Score |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **H8 nested outside option** (internal; outside support: RecSim's single no-click logit is the plain-MNL form, so a deviation from it would be generator-specific) | Let P(no click) scale with slate quality differently from MNL, e.g. a nest or a learned function of the event log-sum | Global AUC is almost all cross-event, so a has-click lever moves every row of an event. IIA log shows a competitor coefficient of −0.18 where MNL predicts 0 | Run `pt2_iia.py` on a twin warm-gate file. If the twin also shows about −0.18, it is an artefact: close. If the twin shows about 0, fit a nested outside option in slatenet | Yes / safe | +0.0005 (+0.002 if real) | 0.15 | 0.5 h test, 1 day to build | best of a weak set |
| 2 | **Anisotropic posterior-predictive scoring** (Lu, Ie & Sha 2020 mean-field; = H9) | logit / √(1 + π/8·β²·uᵀΣ_v u), with Σ_v from each item's softmax Hessian | E[softmax] ≠ softmax(E) at β ≈ 6. POST_ITEM used only an isotropic n-based shrink | Compute an 8×8 Hessian block per item at the fitted V and rescore the posterior model. Compare within and global AUC | Yes / safe | +0.0002 | 0.2 | 2 h | low |
| 3 | **Pick finals by validation, not public** | Public-minus-private SD of a two-model difference is 0.0013 (measured, `r5_split.py`) | Protects rank and costs nothing | Already measured | n/a | 0 AUC, avoids a −0.001 mistake | n/a | 0 | do it |
| 4 | Errors-in-variables weighting of history items | Weight item i in the user's taste by n_i/(n_i+k) | Item cos is lower for rare items | **Run: falsified.** Within-AUC 0.81435 → 0.81429 (k=2), 0.81401 (k=5), 0.81289 (k=20) | safe | <0 | n/a | done | closed |
| 5 | Nuclear-norm low-rank MNL (Kallus & Udell 2016) | Convex relaxation of rank | Rank is known (8), so this is the same as our fixed-rank MLE | None needed | safe | ≈0 | n/a | n/a | closed by argument |
| 6 | vMF James-Stein / empirical-Bayes directions | Shrink towards a prior mean direction | Uniform prior means no target; MLE admissible (Sengupta & Maitra, snippet) | None needed | safe | ≈0 | n/a | n/a | closed by argument |
| 7 | Distillation into one model | Student fits the blend | Selection is **score-only** (webinar about 34:06), so no Phase 1 value. Useful for Phase 2 (code with a wall-clock limit) | n/a | n/a | 0 for Phase 1 | n/a | 1 day | after 4 Nov |

## Facts from the organisers that change decisions (read)
- **Top-15 selection is by leaderboard score only.** "based on score ... the top 15 teams will be selected". The approach is
  "rewarded indirectly" through Phase 2. They review submission histories for exploits and for teams collaborating to get
  around the submission limit.
- **The final score may include the public rows.** The FAQ says the final ranking is "computed on the full evaluation set
  (including rows held back ...)". `INSTRUCTIONS.md` says "private AUC". Worth asking the organisers by email
  (adelaide@bemyapp.com).
- **Phase 2:** an agent offers one item per simulated listener against other teams' agents, over 4 rounds, as executable
  code with a hard time limit on GPU VMs. Our reverse-engineered generator is a ready Phase 2 simulator.

## Honest answer: is +0.0028 reachable by 4 Nov?
**Not from anything found outside.** The internal items left (H8, H9, the SLATE features stacked properly) are each worth
≤ +0.0005 in expectation. Our history is steps of about +0.0005, so four or more independent wins in five days are needed,
and the closed list says that is unlikely. Noise will not close the gap either: a public gap of 0.0028 against teams with
different models is about 2.2 SD of public/private shuffle, so noise alone moves us across the line in roughly 1–2% of
cases. The gap is real. If it can be closed at all, it is in **between-event (has-click) structure**, where one correct
insight moves whole events, and not in more within-event taste precision on CPU. H8 is the cheapest test of that.
