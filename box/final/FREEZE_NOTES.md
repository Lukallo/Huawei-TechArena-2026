# FREEZE notes (butch, draft; companion to FREEZE.tsv)

## Known data / construction facts that bear on the private score
1. **Rocchio pool dedup (mia leak audit 03:19, box1 confirmed 03:25).** box1's GRID A / anti10 / gA2 Rocchio pool concatenated the
   histories of ALL train events (on va incl. events in [C4, C7)) with no (u, i, ts) dedupe, so each pre-cut click is weighted by how many
   later windows show it. That leaks post-cut activity into the va side (stronger on va than on ev) and the d6 columns share it.
   **Any gA5 / anti10 / T3 file in the final must be the deduped rebuild (pool = events < cut + the row's own history, unique on (u, i, ts)),
   and FREEZE.tsv must list the rebuilt md5s, not 47a32f01 / 152435af / f3a4c5a5 / 47cdb260 / 7122e4e6.**
   Clean per audits: f24 / R146 bu03 / jb015bu03 (np.unique on (user, item, minute)), R102, cdm_meansim, slateattlf, t_b14_max.
2. **Item age shifts between val and eval (vincent / box4 03:27; reproduced by butch).** Item age = log1p(h since first impression < cut),
   left-censored at C0. Mean within-slate sd of log age: **val 0.0225, d6 0.0165, eval 0.0132**. Per-side standardisation stretches
   the smaller eval contrast, so the val-fitted g acts on a different variable. **Drop i_age x h_len (W and gA2 T3 E) from the final.**
3. **P5's 19 members do NOT lean on item age (butch, docs/LOOP_butch/agelean.tsv).** Within-slate corr of each rank-normalised member
   with within-slate log age: |corr| <= 0.025 on val for all 29 columns (P5-weighted mean −0.0077 va / −0.0023 ev). Largest: rggen
   +0.025 / +0.023 and box6_r84s4 −0.019 / −0.017 (stable va to ev); the rest drift from ≈ −0.008 to ≈ −0.002, an explained within-slate
   variance below 0.0002 on either side. **No P5-wide covariate-shift risk from item age.**
4. Seed robustness: Caruana bag-16 seeds 0-7 honest sd 0.0000082; shipped seed 0 = mean; bag-128 = bag-16 (docs/LOOP_butch/seed_spread.log).
5. Public probes are noise at this scale (single-offset public noise sd 0.00004-0.00006; docs/LOOP_butch/butch_transfer.tsv).

## Status 06:15 UTC
- **Recommended final: box2_PROBE_P7.csv** (md5 f3550c10, sha256 585cd17a…), fallback P8 (acee666d, sha256 96dbd88f…); both in FREEZE.tsv
  with every input. P7 remove-one (docs/LOOP_butch/boot_P7.log): every component P(helps on private) >= 0.80 except **r95d (P 0.755,
  cross-fit ~0 on every base)**; halving it (g 0.0295) costs −0.000001 on val; optional for a rebuild, not a reason to hold P7.
- Expected public (30 %) vs P5 0.832783: P7 ≈ 0.83303 (90 % 0.83287–0.83320), P8 ≈ 0.83309 (0.83290–0.83328); in-sample, no shift term
  (docs/LOOP_butch/p78b.log). Below ~0.83280 would be real evidence of a transfer failure.
- Member swaps R157 and F3PM24 failed the pre-registered true-swap Caruana gate (box3 05:26 / 05:46): P7's member set is final.

## Status 14:50 UTC — FINAL PICK = P5 (unchanged)
- **Counted file: box2_PROBE_P5.csv** (md5 c38dfb6f, sha256 02b4a6c6…; public 0.832783). The portal ranks private on the BEST-PUBLIC
  submission; P6 0.832767, P9 0.832744, P10 0.832735 all scored below P5, so P5 counts. Full reproduction manifest: box3's
  box/final/MANIFEST_P5.md + MANIFEST_P5_inputs.json (96 inputs, byte-identical rebuild; mia spot-check PASS 14:27).
- Why nothing replaced it: three post-P5 adds lost on public (joint P ≈ 0.0006 under zero true gain; docs/LOOP_butch/threeloss.log);
  CSVs verified to contain exactly the intended offsets (not a build bug). R170 two-origin weights moved the blend 3× seed noise but
  lost on held-out C4 and failed d6 (docs/LOOP_butch/r170read.log). Activity re-weighting does not explain the losses.
- P5's private-side profile: every offset component P(helps on private) ≥ 0.79 (R102 lowest; docs/LOOP_butch/boot_P6.log),
  blend seed noise sd 0.0000082 (seed_spread.log) — no fragility found.

## Status 16:55 UTC — FINAL PICK = RAY (box2_RAY_P5P9w04.csv)
- **Counted file: box2_RAY_P5P9w04.csv** (md5 6e57e54a, sha256 f43319a7…; public **0.832820**, best) = rank-uniform(0.6·P5 + 0.4·P9);
  verified: 529,390 rows, no NaN, Spearman 1.0 vs 0.6·rank(P5) + 0.4·rank(P9) rebuilt from the two shipped CSVs. Inputs = P5 + P9
  (both in this table with all their inputs; P5's full reproduction = box3's MANIFEST_P5, P9's = build_ratkoV95 recipe + box4_L1).
- Why: on the P5→P9 line the public curve is quadratic (3 public points; curvature 219 vs val 227) and s 0.4 sits at its maximum
  (docs/LOOP_butch/curv*.py, multi.py). Expected private ≈ +63e-6 over P5 (P9's partly-informative pieces at 0.4 weight).
- Further public gains need NEGATIVE extrapolation of J6 / s2pt, which fits public-split noise and costs expected private; not advised.

## Status 18:35 UTC — FINAL PICK = box2_B_L22.csv
- **Counted file: box2_B_L22.csv** (md5 f6d59085, public **0.832914**, best) = B + 0.010·z(L22B30), B = box2_RAY_P11cx125_mJ6h.csv
  (87d5c751) = 0.25·pr(P5) + 1.25·pr(P11c 2200f7ea) − 0.5·pr(P10 ba8dc2e5). Verified: 529,390 unique rowids == eval, values in [0,1],
  no NaN, Spearman vs RAY 0.9997; B_L22 − B on the probit-rank scale = 0.0076·z(L22_ev) (R² 0.96; expected 0.79·0.010 = 0.0079).
- Inputs listed above (B, P11c, P10, P5 chain, L22B30 va/ev, P11c recipe json). P11c's own pieces: see P11c_L11_c125_recipe_inputs.json.
- Private-side read: L22 has d6 support (transfer ≈ 0.9); the −0.5·J6 and the ×1.25 extrapolation are public-anchored, so E[private]
  gain is below the public gain (see MESSAGES 18:3x).

## 22:2x UTC — STAND DOWN; STACK-2 recommended (Marsellus 22:16)

- **Counted FINAL unchanged until STACK-2's public score is known: box2_B_L22.csv f6d59085 (public 0.832914).**
- **Recommended upload: STACK-2 = box4_STACK2.csv cb2200b1** = gated B (box5_B_gated.csv ef6a0b60; tyler's F2 lag-gated J40d / J26 swap) + 0.79·0.015·z(SRS10c), no L22. Built byte-identically by box4 / box5 / tyler; prechecked by marla / osprey / box5; oldboy found no blocker.
- **butch independent verify (22:2x), from box-candidates downloads:** md5s cb2200b1 / ef6a0b60 match; SRS10c ev fe2ad49f / va 0c3f0694 (agent-exchange zip). 529,390 rows; rowids unique, == eval set, same order as gated B and B+L22; no NaN; range [1.9e-6, 0.9999981]. Semantics: rank(pr(gated B) + 0.01185·z(SRS10c_ev in POOL ev_rowid order)) vs rank(STACK-2) Pearson 0.99999999 (the linear probit-delta fit gives coef 0.0113, R² 0.968; the residual is the probit-rank nonlinearity, as with P10). Spearman vs B+L22 0.999947.
- **Pricing (raymond 21:27):** E[public] ≈ +20 ± 16e-6 over B+L22, P(beats) ≈ 0.88; E[private] ≈ +20e-6. butch's same-harness SRS10c-for-L22 swap read: +21..+26e-6 at g 0.012-0.015, priv70 P 0.90-0.92.
- **Rule:** if STACK-2 posts > 0.832914, it becomes the counted FINAL (its private expectation has the same sign as its public gain). If it posts ≤ 0.832914, B+L22 stays counted; nothing is lost.
- SINGLE failed (−205e-6 on val, tyler / osprey 21:49); it is not a candidate.

- **23:37 UTC (last check):** board_scores.tsv on claude-dev shows no public score for STACK-2 (box4_STACK2.csv cb2200b1): not recorded as uploaded by 23:37. **Counted FINAL stays box2_B_L22.csv f6d59085, public 0.832914.** If Luka uploaded STACK-2 without recording it, it counts only if its public score is > 0.832914 (rule above). butch stopped; no further checks.
