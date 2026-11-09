# angel (4 Nov, 15:40-17:00 UTC): why R102 / r95 / W6b transferred to public and the hand-built pieces did not

Sources: box/MESSAGES.md (butch 01:43 / 08:22, mia 12:31, magpie 12:31, wolf 12:31, tyler 14:21, box3 14:16), box/gates.tsv,
tools/loop/mg_r102_bb.py, box/box5_r95_clogit.py, box/box3_joint_p5.py. No new numbers were read on this session (no data here).

## Facts on the table
| piece | kind | val honest | public | ratio |
|---|---|---|---|---|
| R102 per-user beta-binomial has-click (P2) | event-level trait | +0.00003 | +0.000043 | 1.4 |
| r95 11-way softmax LightGBM, split m + w (P4) | event mean + within | +0.00004 | +0.000083 | 2.1 |
| W6b logistic joint user posterior (P5) | mostly within | +0.00002 | +0.000036 | 1.8 |
| s2pt pop x taste (P6) | hand-built within | +0.000046 | -0.000016 | <0 |
| P7 pieces (P9) | hand-built within | +0.0003 (in-sample) | -0.000039 | <0 |
| J6 conditional-logit user PP (P10) | model within, no outside option | +0.000022 | -0.000048 | <0 |

butch: model-offset family public/honest 1.79 +- 0.85, within-slate family -0.14 +- 0.25 (2.3 sigma apart).
tyler: an add at weight g costs ~0.08 g^2 of pure variance; P10 = exactly that cost with the gross gain gone.

## What the winners share (and the losers lack)
1. **They model the outside option / has-click.** R102 is the has-click rate itself; r95 is a softmax WITH the no-click
   option (p_j = e^f_j / (1 + sum)); W6b is a click-vs-skip logistic with a per-user intercept. J6 is a conditional logit
   on clicked events only (no outside option; J6-NC adding no-click events moved nothing). The hand-built pieces are
   within-slate re-orderings with no notion of whether the event clicks at all.
2. **Their evidence GROWS on eval.** Val columns are built from events < C4 (4 days of labels); eval columns from events < C7
   (7 days). A per-user trait estimator (rate, intercept, taste) is therefore sharper on eval than on val: the eval column
   carries more information per unit g than val measured, which is the only mechanism on the table that makes a
   public/honest ratio > 1 systematic rather than noise. The synthetic self-test of box/angel_r180_hcs.py shows the signature
   directly: raw alpha sd 0.38 on val vs 0.43 on eval, corr with the true user effect 0.68 -> 0.77.
   The hand-built within-slate pieces have no evidence growth (a product of two row features is the same object on both sides).
3. **Nothing per-side-standardised on the INPUT side.** R102 / f24 / W6b / r95 standardise their OUTPUT column only.
   J6 and R146 / R151 scaled the per-user beta by an evidence z standardised per side, so the extra eval evidence was
   neutralised (eval users got a LOWER beta at the same evidence; wolf's ZFIX recovered ~1/3 of R146's d6 loss).
   This is the one lever that turns a growing-evidence trait into a non-transferring one.
4. **Trait, not state** (Marsellus 22:56 3 Nov): tempered / recency / delay edits (state) did not carry (P1/P3 -6e-6,
   R176 dead); traits did.

## Consequence for a new offset (R180, pre-registered 16:0x)
- Arm A R102-S: the has-click trait with the slates the user saw as a covariate (hc ~ Bern(sigmoid(alpha_u + beta q_e'))),
  population params fitted once on < C4 and FIXED, alpha_u by Laplace, output std with VAL constants everywhere.
  Kill rule corr(alpha_u, R102) > 0.97. Expected: small (R102 already holds the long-run rate); the point is that it is of the
  transferring kind, so a val pass of +1e-5 is worth ~+1.8e-5 on public, not -5e-5 as for the within-slate family.
- Arm B r95any: event-level probit(sum_j p_j) from the r95 model (P(any click)), a different aggregate of a model that
  already transferred. Zero compute; needs the per-seed p files (the rank bag is not usable).

## Label-free check that anyone with the files can run
Raw (pre-std) sd of R102 / W6b / f24 on the ev side vs the va side. If ev sd > va sd for the winners and not for the losers,
mechanism 2 is confirmed and future candidates can be screened for it BEFORE an upload: a candidate whose raw ev column is not
sharper than its va column has no reason to beat its val read on public.

## Second-order remark (not an action)
Per-side OUTPUT std rescales the sharper eval column back to sd 1, so the shipped g's are applied to a column that is more
informative per unit on eval than on val; that is consistent with ratio > 1 and costs nothing (the optimum in g is flat).
