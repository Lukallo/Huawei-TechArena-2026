# CYCLE 4 / Fable (magpie-fresh-eyes, 3 Nov 2026 ~02:40 UTC, contrarian): scoring mechanics, eval-set structure, board history

Premise for this cycle: the modelling is at its limit (CYCLE1-3B, J40 re-audit, twin check); look where nobody looked.
Board combo8 0.832342 (combo9 0.832334, val 0.81893); 15th 0.832727; target 0.833 by 06:45 UTC. Read-only: INSTRUCTIONS,
`box/gate.py` + `box/box2_combo.py` + `box/final/MANIFEST_combo8.md` (claude-dev), `box/board_scores.tsv`, `leaderboard/live.md`
(main), the carry audit, Nihal's A1/A2 notes (main agent-exchange), BIGSTEP areas 2/3/6, PANEL, AUDIT F9, CYCLE1-3B, J40_REAUDIT,
box/RESULTS + MESSAGES to 02:22 UTC. No Python; one shell read of the local `box2_a2_combo8.csv` (sort -u / sort -g).

## 0. Verdict
**All three contrarian areas are closed, by the record plus one check run here.** (1) The submission layer loses nothing:
529,390 distinct values in the shipped combo8 CSV (zero ties), adjacent-rank spacing 1.9e-6 against a 1e-7 print resolution,
and the final rank/(n+1) is a monotone transform (AUC-invariant by definition); the only scale-sensitive piece of the a2-form,
the R and J terms, is standardised per side (eval sd 0.3605 vs val 0.3611). (2) Every label-free eval-set structure that could
carry information is either in production (all 529,390 eval impressions in the exposure SVD, own-slate fold-in, eval histories in
the click log, delay/gap features) or measured null (eval item frequencies, timing, sessions, slate composition, self-training).
(3) The board offset is constant: board - val = +0.0134 +- 0.00008 over ten uploads from r6_rg to combo9 (slope 1.03), i.e. no
systematic val->board shift to correct; the remaining "carry" wobble is the 0.0001 public SE the carry audit already priced.
What is left is three label-free checks worth <= +0.00003 each (section 4) and one reframing: the +0.0004 public gap to 15th is
about half of one SE of a between-TEAM public difference, so the public 15th line is not a target a +0.0004 honest gain reaches
reliably; the pick rule (expected private) is the right objective.

## 1. Submission / scoring mechanics

| question | what the code does | status |
|---|---|---|
| Rounding ties at 529k rows? | `box2_combo.py:116-120`: `p = rankdata(ev)/(n+1)`, `to_csv(float_format="%.7f")`. Spacing 1/529,391 = 1.889e-6 = 19 units of the print resolution. Checked on the local shipped `box2_a2_combo8.csv`: 529,390 rows, **529,390 distinct values**, all 9 characters, min 0.0000019 / 0.0000038 / 0.0000057, max 0.9999981. `box_best_2nov.csv` also 529,390 distinct. | DEAD (0 ties). BIGSTEP area 2 had 527,985 distinct on an older gate.py file (`np.round(p,7)` on a /48 rank mean: unit 3.9e-8 < 5e-8, so ~1,400 adjacent near-ties merged; adjacent rows are ~50/50 w.r.t. label, loss ~1e-8). combo files do not use that path. |
| Low-tail resolution? | p is uniform on (0,1) by construction (a rank), not a probability: the no-click mass sits at 1.9e-6 spacing like everything else. | n.a. |
| Double ranking loses between-event scale? | The final rank is a strictly monotone map of `ev` (ties only where `ev` ties, none observed), and AUC depends only on the order. Inside the blend, members are rank-normalised (`gate.py:35 nrm`), rank-mean-weighted, then `probit(rank(b)) + R + 0.105 J`. The between-event scale that matters for the metric is the one of `ev`, which is fully kept. | DEAD by identity |
| Rank-mean vs probit-mean of members (Q46 measured on the pool)? | Q46 +0.00001 (pool), L31 bake-off +0.00002 (8-kept set, pre-G6/J26; `bag48_probit_all` was the best_2nov recipe). Not re-measured on the combo9 set (18 members incl. MNL shares and GBDT probabilities, whose raw scales differ most). Rank normalisation makes the member scale irrelevant, which is exactly why the two agree to 1e-5: the Caruana weights absorb any monotone per-member transform up to the tail shape. | OPEN, cheap: check C1 (section 4), expected |d| <= 0.00003 |
| Non-rank-normalised terms R, J: eval-vs-val scale drift changes their effective weight? | The only scale-sensitive piece. Nihal's notes: `cen` = within-event centred, divided by its sd over all target rows **per side**; J eval sd 0.3605 vs val 0.3611; R = two fixed within-event-centred A1 terms, same construction. g = 0.105 cross-fitted 0.10-0.11. | DEAD (per-side standardisation; drift < 0.2 %) |
| Seed asymmetry val vs eval? | `gate.py load_ev` rank-averages comma-separated seed files; `load_va` takes one file. Members whose va is a single seed but ev a bag have a val-fitted weight that understates their eval quality (upside-only, cannot hurt). rgxe/rgxg6/rggeng6 are 7-seed on BOTH sides; J26 members 2-seed both sides; pool MNL `*_seed0` single both. | DEAD-ish; J37/J38 4-seed swaps (same information, variance only) are the fix box2 already holds for combo10 |
| Cross-host reproducibility | box3 J11b: BLAS sum order flipped ~4,200 near-tied ranks (max |d| 1 rank step, AUC |d| 1e-9); box2 fixed `wblend` fixed-order; lock file written. | DONE (no score effect) |
| Format side channels (row order, id ranks, minute, file order) | F3 1d, R4 H6, wasabi audit, box3 b6 (within-minute rank AUC 0.5005). | DEAD |

## 2. Leak-free transductive structure in eval.csv (each eval user once; one first event at/after C7)

Rule as the team writes it (BRIEF/PANEL): labels and impressions strictly before the row's cutoff + the row's own slate; eval
slates only as label-free impressions. INSTRUCTIONS forbid using eval LABELS; eval-wide label-free statistics are legal under the
competition text and inside the team rule as written (BIGSTEP (c)). Nothing below is a rule question unless marked.

| eval-set structure | who uses it / what was measured | status |
|---|---|---|
| All 529,390 eval impressions (every user's first target slate) in the item-side exposure SVD and in e_u | `r5b_expo.exposure_feats`: production in every exposure family, head and MNL branch; T16/T21/T23 +0.0002..+0.0004 | IN PRODUCTION |
| Own slate as evidence on the user (sampler conditions on the user) | own-slate fold-in (same code); slates carry no TASTE (SLATE_EVIDENCE R^2 -0.14, T14/T19; rg matching AUC 0.508) | IN PRODUCTION / DEAD for taste |
| Items shown in many eval slates but few train slates (sampler drift, eval item weights) | Q44: all-target-slate count and +-12 h local count within 0.500, residual -0.00002; R14 f_i -0.00060; sampler static (box4 b1, box3 b4); Q15 eval-strength exposure factors +0.00000 (flagged rule-wise for other users' post-cutoff impressions, and null anyway); 0 cold items in eval | DEAD |
| Eval users' histories (clicks < their event; all < C7) | `build_click_log` merges train + EVAL histories + train labels (BIGSTEP area 3): warm-up clicks of eval-only users are in every item fit; Nihal: all 363,008 eval-history clicks in [T0, C7) match labelled train clicks, so eval histories add only warm-up clicks, already merged | IN PRODUCTION; no further information exists (the eval event is the user's FIRST post-cutoff event, so its history cannot hold post-cutoff clicks) |
| Eval users' history OVERLAP with each other (co-click graph incl. eval-only users) | the merged click log feeds rglgb/rgxg6 co-click columns, G6, L14, A2; SGNS item2vec on the same sequences = Q14 near miss, now J40g on box1 | COVERED / RUNNING |
| Time of the eval event relative to the cutoff (delay) and to the last train event / last history click | `hrs_since_cut`, `h_since_last_h`, `h_span_h`, `u_since_last_imp_h`, RATES in every GBDT; has-click flat in delay 0.620-0.638; delay > 72 h scaling +0.00003 (Q43/H4); delay x exposure +0.00001 (Q40); D2b far split 0.641 vs 0.634 extrapolated; F7/F15/T8 activity channel dead; J40c delay>=48 h target populations running on box3 | DEAD / RUNNING |
| Eval time_bucket / day_type / minute | time bucket dropped (no signal, NOCAL); B13 time patterns null; within-minute sessions null | DEAD |
| Eval slate composition (repeat count, popular count, group crowding) | EV block (max/lse/mean/rank/gap), n_rep/n_seen, in_hist_*; IIA holds (Q25/T1); crowding +0.0002 within (b4 b2); Q9 slate aggregates +0.00007 | IN PRODUCTION / DEAD |
| Eval population as the training target (first event per user, 7 days of history) | TARGETS=all frames; first-only -0.00029; eval-mix weights -0.00040; delay-matched 0 (BOX C); B10 eval-mix gate RUNNING box1; osprey p4 OSPW=first running; B18 VAL_DAY=6 order stable | DEAD / RUNNING |
| Self-training / pseudo-labels on eval rows | R5 r14 +0.00012 light model, absorbed; transductive note (main) agrees it is neutral-to-negative with a strong base | DEAD |
| Public/private split is by ROW (not event) | only changes the SE of a file difference (carry audit: 0.00008-0.00010 public vs a2); the expected AUC of a random row subset is the full AUC; no exploit, no correction | n.a. |

Reading: there is no unused label-free eval structure left. The one thing a later reader might call "untried" is a second-hop
use of the eval co-click graph (item2vec on eval histories), and that is J40g.

## 3. Board history: is there a systematic val -> board shift?

Ten uploads with a val side on the record (val = honest nested where it exists, else in-sample full-val; board = `box/board_scores.tsv`
+ r6_rg from RESULTS):

| file | val | board | board - val |
|---|---|---|---|
| r6_rg pool (Adarsh) | 0.81747 | 0.830878 | 0.01341 |
| box_auto_1 | 0.81773 | 0.831055 | 0.01333 |
| box_auto_2 | 0.81795 | 0.831295 | 0.01335 |
| box_r7joint_refit | 0.81821 honest (0.81830 in-sample) | 0.831780 | 0.01357 (0.01348) |
| box_best_2nov | 0.81827 honest | 0.831782 | 0.01351 |
| box2_r7joint_a2 | 0.81849 (r7joint + 0.00028) | 0.832010 | 0.01352 |
| box2_a2_combo2b | 0.81869 (a2 + 0.00020; in-sample 0.81873) | 0.832088 | 0.01340 |
| box2_a2_combo6 | 0.81875 (a2 + 0.00026) | 0.832191 | 0.01344 |
| box2_a2_combo8 | 0.81882 (a2 + 0.00033) | 0.832342 | 0.01352 |
| box2_a2_combo9 | 0.81888 (a2 + 0.00039; in-sample 0.81893) | 0.832334 | 0.01345 |

- Offset 0.01333..0.01357, sd ~0.00008 = the public SE of a file difference (carry audit 0.00008-0.00010). End-to-end slope
  (r6_rg -> combo9): +0.00141 val -> +0.001456 board = 1.03. Within the combo era (a2 -> combo9): +0.00039 honest -> +0.00032
  public (0.83x), -0.7 SE. **No systematic shift to correct**; the carry audit's conclusion (noise, not optimism beyond ~+0.00003
  selection) stands on the full ten-point history.
- The level offset (+0.0134) is the eval population (7 training days, first events, 1.75x day-4 item clicks); B18 and the day-6
  G6 checks already price the only component that could re-weight members at eval (G6 carries at 0.6x; order stable).
- **Reframing of the 15th-place target.** L19's paired public SE for two files at rho ~0.997 is 0.00016. Between two TEAMS at
  within-event rho ~0.90-0.95 (where our strongest decorrelated member sits vs the blend) the SE scales by ~sqrt((1-rho)/(1-0.997)),
  i.e. 0.00065-0.0009. The 0.000385 gap to 15th is therefore ~0.4-0.6 SE of a between-team public difference, and the ten-team
  cluster 0.8324-0.8333 is one SE wide (BIGSTEP S1 said the same about the leader). A +0.0004 honest gain would put us at 15th
  with P ~0.6, not 1; a +0.0007 gain with P ~0.8. The private board (70 %) halves these SEs but the ordering inside the cluster
  will still move. Action: none for the model; for the pick, the carry audit's expected-private rule is already right. Check C3
  below replaces my sqrt scaling with the measured number if the coordinator wants it in writing.

## 4. The checks worth running (all label-free, none > +0.00003 expected; ranked by cost)

- **C1 (box2, 3 min): probit-vs-rank member normalisation on the combo9 set.** In `box2_combo_va.py` build the member matrix
  with `norm.ppf(rankdata(x)/(n+1))` instead of `rankdata(x)/n` (and the same in `pool()`), re-run the honest nested
  (house halves, Caruana inside) vs the rank version. PASS bar as any combo step (>= +0.00010 4/4). Expected |d| <= 0.00003
  (Q46 +0.00001, L31 +0.00002); the MNL-share members are the only reason to re-ask. Leak: val labels only, cross-fit.
- **C2 (any box, 1 min, label-free): seed-count table va vs ev per combo9 member** from kept.json paths. Any member with ev bag >
  va bag: use the matching bag on both sides (J37/J38 4-seed files exist). Expected <= +0.00002 (variance only, J37/J38 showed
  -0.00001/0 as replacements).
- **C3 (box3, 2 min with `box3_carry.py` masks): between-team public SE.** Paired 30/70 row masks on (combo9_va, rglgb_va) and
  (combo9_va, rgxg6_va) (rho 0.906 / 0.955 proxies for another team's file): report SE_public and SE_private of the AUC
  difference. Writes the number behind section 3's reframing; no gain.
- **C4 (done here): tie / resolution audit of the shipped CSV**: 529,390 distinct values, spacing 1.9e-6, `%.7f`. Nothing to fix.
  Suggested one-line guard in `box2_combo.py` before `to_csv`: `assert out.predicted_probability.round(7).nunique() == len(out)`.
- **C5 (laptop, 1 min, label-free, optional): per-member eval/val within-event spread ratio** of the probit ranks (pool `ev_*`
  vs `va_*`). A member whose within spread grew >> the others' at eval is the only way rank weights could be mis-set by the
  eval volume; B18 (VAL_DAY=6 order stable) says no. Expected: ratios within 0.95-1.05; no action either way.

## 5. Not proposed, with the reason
- Any correction of the final file's value scale (temperature, per-event flattening, calibration): monotone or measured null
  (B2 lambda* 1.0, Q41, F4 g = 1.0, D2a/D2c, CYCLE3 S3 osoft/oguard).
- Eval-wide statistics beyond production (item eval frequency, eval-time popularity, cross-user slate overlap): Q44/R14/Q15 null
  and the sampler is static; the only legal-and-unused eval structure (co-click graph incl. eval-only users via item2vec) is J40g.
- Public-board-driven file selection or "carry" corrections: ten uploads say carry 1.03 +- noise; pick rule L19/L30 + carry audit.
- Pseudo-labelling / test-time adaptation: R5 r14 absorbed; the main-branch transductive note reaches the same conclusion.

## 6. Where the compute should stay
J15 (YASASHWI70, box1), J40e (Q49 BPMF/WALS-16 sibling of rgxg6, box1), J40f (sphfit bundle), J40b/c/d, J40g (Q14 SGNS), B10
(eval-mix gate). Nothing in this cycle competes with them for a core; C1-C3 are minutes and informational.
