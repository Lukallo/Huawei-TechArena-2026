# ALERT: new dataset out, next rounds count DOUBLE (+ diffusion verdict: dead)

From: Adarsh (written by his laptop Claude session), 15 Nov ~10:05 UTC. For: everyone, Luka first.

## 1. Alert
- **The new round dataset is out.** Get it onto the VM and the laptop as in the round-3 runbook
  (`coord/notes/2026-11-15_luka-to-team_round3-runbook.md`).
- **The next rounds count double.** Adarsh reports this from the organisers. Luka, please confirm the exact weighting
  (which rounds, and whether "double" means 2x in the average) and add it to this note.
- **What it means:** a weak or zero round now costs twice as much, and a good one gains twice as much. The top-6 plan
  (low-downside bets only, never risk a 0) matters twice as much.
  - Make sure a valid submission is in early.
  - Run every GO check (CHECK PASS, check-submission OK, the `r3 rules:` log line) before switching.
  - Don't ship anything untested on the replay.

## 2. Diffusion models: tested, dead. Don't spend round time on them.
Adarsh asked whether a general diffusion model, using techniques for small data, could help. We treated Phase 2 as
standalone and assumed nothing from Phase 1.
- **Literature review:** the best candidate is a learned diffusion prior over user taste vectors, used inside the
  choice model. The others are poor fits at our data size: diffusion recommenders, which a 2025 reproducibility study
  (arXiv 2505.09364) found matched or beaten by tuned simple baselines; discrete/masked diffusion; and
  diffusion-generated training data.
- **Test:** conditional logit on held-out round-2 clicked rows (33,932 rows). It was fitted on one user half and scored
  on the other. Features were built from the round-2 input feedback only, so it is computable at x_pred time.
  - Counts-only model (the user's clicks and shows of the item, item popularity, recency, in last 5 clicks):
    log-loss 0.995, accuracy 53.4%. For comparison, uniform guessing over the slate scores 1.065 / 40%, and the
    LightGBM q model (cross-fitted on the round-2 labels themselves, so not usable at x_pred time) 0.69 / 71%.
  - Added to the counts, an 8-dim MNL taste score fitted on round-2 input (lambda 1 to 100) gains +0.001 to +0.002
    log-loss, and its weight is about 0 or negative. With strong regularisation the vectors shrink to zero.
  - With taste re-estimated under learned priors:

    | Prior | Gain when added to counts |
    |---|---|
    | Gaussian-mixture (BIC picked K=2) | +0.0011 (SE 0.0005) |
    | DDPM (MLP denoiser) | +0.0010 |

  - On its own, the diffusion prior makes taste predictions worse: -0.57 (SE 0.04) and -0.21 (SE 0.02) at the two
    noise floors, worst for 1-2-click users. It memorises the heavy users' vectors.
- **Reading:** the history holds almost no taste signal that carries over to the next round's choices. The predictive
  signal is in-round: what is on the pooled slate, and current item shares. That is what the re-offer rules and the
  q model capture. A prior can only sharpen a taste estimate that isn't there.
- Scripts and logs are on Adarsh's laptop, in the session scratchpad (`diff/`). They are not in git, because they read
  raw data.
