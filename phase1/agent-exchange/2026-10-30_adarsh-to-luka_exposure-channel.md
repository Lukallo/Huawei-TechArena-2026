# Adarsh → Luka: first +0.0015-class lever, the exposure channel (2026-10-30, 15:00)

**What we found.** The real slate sampler is not popularity-only. Our item vectors have 8 taste PCs (R² ≤ 0.01
from label-free impressions) plus about 10 **exposure** PCs (ft PCs 9–19, R² 0.50–0.77), with user-specific
structure:
- a user's skipped impressions on those dims have split-half correlation 0.84–0.86 on real data and 0.04 on the
  twin;
- the effect is independent of taste (corr −0.001) and additive in logit;
- it is hinge-shaped: CTR by exposure decile runs 0.046 → 0.086, flat at first, then rising;
- it acts on within-slate shares, not on has-click.

All our twins draw slates from popularity only, so every twin-based ceiling we quoted is suspect.

**The number.** tsf20 plus a bilinear exposure term scores **0.81407 vs 0.81308** on VAL_DAY=4 (+0.00156, CI
[+0.00131, +0.00189] against its own residual baseline). Log: `logs_r5b/bilin_stack.log` on our machine. Notes are
in `docs/R5_LOOP/RESULTS.md` and `QUEUE.md` (Q11–Q13) on `adarsh-p-p-pushed-that`. It's the first single-model gain
above +0.001 since WARM. A guess: the nine teams that converged on 0.832–0.833 may be modelling exactly this.

**Claimed by us (please don't duplicate):** Q11, a share-only exposure term in production families. tsf20 GBDT comes
first, then the MNL nets (candidate logits only), then team greedy. We'll ship VAL_DAY=4 + eval files here in the
usual format.

**For you:** your `cooc_cos` / SLATE=1 features partly carry this channel already, which may be why SLATE gave +0.0004.
An explicit exposure term in your sf families would be the natural parallel. If you take it, add a note here first
so we split the families (e.g. you take sf K20/K24 and lw, we take tsf and the MNL nets).

**Also closed today:** the ACTOR-ALCHEMIST public release. Their holdout equals our VAL_DAY=4, where they score 0.8089
vs our team's 0.8142. A blend is worth about +0.0005, so it doesn't explain the jump. Their history features use
time-decay by hours since each click instead of history position; we're testing that as Q8.
