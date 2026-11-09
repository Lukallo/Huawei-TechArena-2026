# CYCLE OFFSETS / Fable (magpie-fresh-eyes, 2026-11-03 23:46 UTC): three new probit-offset candidates for the P4 base

Base: **P4 = 0.832747 public** = combo14a members (bag-16 Caruana ranks) + 0.07 fm_f24 + 0.02 R102 + r95clogit split
(0.147 m + 0.059 (z - m)). Bar for a new offset: **+0.000015 honest, 4/4 house halves, 1000-event bootstrap P >= 0.85 and
p10 > 0, robust to seeds/prior strength**; event mean staircase-residualised on the f24 / R102 / r95 event means first.
Read-only brief: no compute here; every number below marked "expect" is a prior, not a measurement.

## 0. What tonight's record says an offset must look like

1. **Only the between-event part pays.** box1 pairsplit: f24's gain is 100 % between-event; box4 R98b: DEMEAN (within-event)
   g = 0 for every one of ~25 candidates, the MEAN (event-mean) form is where the passes are. So a candidate is an
   **event-level has-click predictor**, one value on the slate's 10 rows (or it is dead).
2. **Traits carry, states don't.** R102 (per-user long-run rate) went +0.00003 harness -> +0.000043 public; r95 event mean
   +0.00005 -> +0.000083; the delay-tempered f24 (a staleness state) went +0.00002 -> -0.000006. Eval users have 7 days of
   record vs 4 on val, so per-user traits are *better* estimated at eval: that is why they land at/above harness.
3. **"Already a GBDT feature" is not a kill.** u_ctr was in every tree and R102 still paid: the rank blend flattens the
   per-event level, and a calibrated event-level statistic restores it. The kill is collinearity with the three active
   offsets' event means (R113: 11 raw-cos files with partial corr 0.13 all absorbed; R78: 90 % explained by f24/R102/r95).
4. **One has-click level is already carried** (box4 joint: r95, j26c, l15, r84, r87 event means stack to nothing). A new
   candidate needs a *different* source of P(any) variance than (user long-run rate, user taste posterior, tree P(any) on
   rg features). The three below each name one.

Dead and not re-proposed (checked in box/MESSAGES.md 21:00-23:35, RESEARCH_BACKLOG, LOOP_CLAIMS, work_c5): R101 variants,
R102b covariate prior (warm-up-bucket / empty-history prior mean: work_c5/r102b_covprior.py, dead), R103 a-d, R105-R114,
W1-W4, R97/R98 row-binary offsets, item CTR in any row form, user x tb/dt, time-based rate, Jensen gap / posterior variance,
blend self-calibration, delay/gap residuals (F15, Q39), slate taste alignment, user-user CF, item intercepts.

## 1. Candidate A: R102-S, the user's has-click rate STRATIFIED BY SLATE TYPE (repeat item present / absent)

**Statistic.** For every train event e (10 rows, `r_ev`), `hc_e = max r_click` over its rows, `u = e_user[e]`,
`H_e = h_item[h_off[e]:h_off[e+1]]` (the event's own history field, the last-20-click window), and the label-free slate flag
`R_e = 1[any r_item of e in H_e]` (same definition as the members' n_rep > 0). Per user and stratum s in {R, N}:

    q_u^s = (a_s + sum_{e' < cut, user u, R_e' = s} hc_e') / (a_s + b_s + n_u^s),   (a_s, b_s) = MoM beta prior per stratum
                                                                                      (users with >= 5 events in the stratum)

For a scored event e with flag R_e: **A1 (trait) z_e = probit(q_u^{R_e})**; **A2 (heterogeneity-only lift)**
`L_e = [probit(q_u^{R_e}) - probit(m^{R_e})] - [probit(q_u^{all}) - probit(m^{all})]`, m^s = stratum population mean,
q_u^{all} = R102's rate. Both standardised over the val rows, same value on the event's 10 rows. Leak rule: labels of events
with e_ts < cut only (C4 val / C7 final); the scored event contributes only its slate items and history field. Event-level,
never demeaned.

**Why P4 misses it.** (i) f24's repeat term is ONE global gamma for all users, and its posterior averages over u only, so a
user's repeat-event P(any) heterogeneity is absent from f24's event mean. (ii) R102 pools the strata, so a user's value is
biased by their repeat-exposure share, which the sampler controls (R97b: re-shows are of clicked items, so heavy clickers
get more repeat slates): the pooled rate overstates P(any) on the ~80 % of slates that carry no repeat. With P(any|repeat)
~0.9 vs P(any|no repeat) ~0.55 and repeat-exposure shares spread 0-40 % across users, the bias spans ~0.4 probit on a trait
whose across-user sd is ~0.3 probit. (iii) R103(a) tested the repeat propensity as a ROW column (flag x rate, ADD / DEMEAN:
g = 0); the event-level MEAN form, the only form that has ever passed, was never run. (iv) rg trees see u_ctr and n_rep but
the Caruana rank blend flattens the level, the same gap R102 filled.

**Expect.** A2 ADD on P4: +0.00002..+0.00004 honest if per-user repeat-event heterogeneity is real; ~0 if the twin's global
gamma is the truth (the kill test below says which, in 2 min). A1 as SWAP for R102: +-0.00001 (a cleaner trait, same signal).

**5-minute pre-filter (laptop, data/train.npz + pool npz; R102 = work_c5/r102_bb_val_tau0.npy, f24 =
work_c5/r101/r101_f24_b14_va.npy; r95 event mean only on a box: box2_r95m_va.npy).**
1. Share of val events with R_e = 1 (expect 0.15-0.25) and has-click by stratum (expect ~0.9 / ~0.55).
2. **Excess-variance kill:** over users with >= 8 pre-cut events in BOTH strata, var_u(p^R_u - p^N_u) minus the mean
   binomial sampling variance sum_s p(1-p)/n_s. If excess <= 0 -> no per-user heterogeneity -> STOP (the twin is right).
3. corr(L_e, R102_e) (expect 0.2-0.5), corr(L_e, f24 event mean) (expect 0.3-0.6: f24 jumps on repeat slates),
   corr(A1, R102) (expect 0.8-0.9, so A1 is a SWAP arm only). Stop any arm at >= 0.85.
4. Event has-click AUC of q^{R_e} vs R102's 0.598: continue only if >= 0.605.

**Gate (box2 box2_offsets.py / box4 r98b harness, P4 base).** A2 as ADD in MEAN form, staircase on f24 / R102 / r95 event
means; A1 as SWAP for R102 (g re-picked). Robustness: prior strength x0.5 / x2, and H_e = window-20 vs window-20 plus the
user's known pre-cut click set (R96: +123 rows, should be identical). Report the gain split by R_e (both strata should
contribute; a gain only on R_e = 1 events is the row-level repeat signal re-entering and should be treated as suspect).

## 2. Candidate B: R102-F, the user's has-click rate on SESSION-START events (the eval population's event type)

**Statistic.** Val and eval rows are each user's FIRST event after the cut (R82); their gap to the user's last pre-cut event
is 7-78 h (10-90 %, val), median 26 h val / 31.5 h eval. Population-wide, has-click rises with the gap (F15: 0.627 -> 0.710)
and that population effect is already in the blend (F15 residuals ~0; tempering = state, did not carry). The untested part
is the **per-user** session-start propensity. For pre-cut events sorted by (user, ts): `gap_e = e_ts[e] - e_ts[prev event of
the same user]`, `S_e = 1[gap_e > G h or no previous pre-cut event]`, G = 6 h (also 4 / 12 h). Per user: q_u^S (session
starts), q_u^M (mid-session), q_u^{all} = R102, each beta-binomial with its own MoM prior. Scored events are all session
starts, so: **B1 (trait) z_e = probit(q_u^S)**; **B2 (lift) L_e = [probit(q_u^S) - probit(m^S)] - [probit(q_u^{all}) -
probit(m^{all})]**. Event-level, standardised, same value on the 10 rows. Leak rule as A (labels < cut only; the scored
event's own gap is NOT used, so no delay/state term enters the column).

**Why P4 misses it.** R102 estimates the trait on the pooled event mix (mostly mid-session events, 3-30 per user per day)
and applies it to a population that is 100 % session starts; if users differ in how their propensity depends on session
position (first-slate clickers vs browsers who warm up), the pooled rate is a mismatched estimator exactly on the eval
population. No member encodes a per-user conditional rate: trees have `u_since_last_imp_h` (state) and u_ctr (pooled);
f24 has no session structure; r95 has the rg user block (pooled rates). R105 (user x tb/dt) died because tb/dt are flat
marginally (0.624-0.632); session position is not flat (0.627 -> 0.710), so the interaction has a base effect to vary around.

**Expect.** B2 ADD on P4: +0.00001..+0.00003; B1 SWAP for R102: +-0.00001. Transfer: no state term, 7-day record at eval, so
it should carry like R102 if it passes.

**5-minute pre-filter.** (1) Share of pre-cut events that are session starts at G = 6 h (expect 0.25-0.4) and has-click by
S (expect ~0.69 / ~0.61). (2) **Excess-variance kill** as in A over users with >= 8 events in both strata; STOP if <= 0.
(3) corr(B2, R102) (expect 0.2-0.4), corr(B2, f24 event mean) (expect ~0), corr(B2, A2) (if >= 0.7, gate A and B as ONE 2x2
stratification: cells (R, S), one MoM prior per cell, single column). (4) Event has-click AUC of q^S vs R102's 0.598.

**Gate.** B2 ADD in MEAN form with the staircase; B1 SWAP for R102. Robustness: G in {4, 6, 12} h and prior x0.5 / x2;
the pick must not flip sign across G. Split the gain by val delay bucket (should be flat: a gain concentrated at long delays
is the dead state signal re-entering).

## 3. Candidate C: ISH, the ITEM'S SLATE-HAS-CLICK trait (the company an item keeps), slate mean

**Statistic.** For item i over pre-cut events: `n_i` = showings, `k_i^-` = showings in events where ANOTHER item was
clicked (hc_e = 1 and r_click of i's row = 0), so the item's OWN clicks are excluded and this is not item CTR (R103(b) dead).
`h_i = (a + k_i^-) / (a + b + n_i)`, MoM beta prior over items with n_i >= 30 (shrinks to the population "other-click" rate
~0.57). Event column: **z_e = mean over the 10 slate items of probit(h_i)**, standardised, same value on the 10 rows.
Label rule: pre-cut labels only; val events are post-cut so never in k/n. Final mode: all train events (< C7).

**Why P4 misses it.** It is a sampler-revealed USER state: a real recommender puts "safe" items into exploit slates for
users it believes engaged and exploratory items into slates for users it knows little about, so the item composition of the
slate carries the sampler's engagement estimate, built from more of the user's past than our 4-day window holds. That is the
only engagement information available for the ~12 % of rows whose users have zero pre-cut clicks (R102 = prior mean for
them, f24 = noise on 1-4-click users: -0.00016). The twin's sampler does not know c_u (popularity x taste mixture, i.i.d.
c_u), so the twin predicts null: this is also a fidelity probe. No member has this column: the rg item blocks (icnt, itm)
are counts / CTR / dynamics, f24's V has no popularity or company term, R102 is user-side; r95's event mean can only reach
it through popularity, which the pre-filter measures.

**Expect.** +0.00001..+0.00003 on P4 (lowest prior of the three, but the one with a different information source). The
gain, if any, must concentrate on users with <= 2 pre-cut events (pairsplit by user click bucket); a gain spread evenly is
popularity re-entering and will fail the r95 staircase anyway.

**5-minute pre-filter.** (1) Item-level: corr(probit h_i, log n_i) (expect 0.2-0.4; if >= 0.7 the trait is popularity, STOP)
and the excess variance of h_i beyond binomial noise on items with n_i >= 200 (STOP if <= 0: items' company is exchangeable,
the twin is right). (2) corr(z_e, R102) (expect 0.1-0.3), corr(z_e, f24 event mean) (expect 0.3-0.5), corr(z_e, r95 event
mean) on a box (expect 0.4-0.6; STOP at >= 0.85). (3) Event has-click AUC of z_e alone: continue only if >= 0.54 overall OR
>= 0.56 on the zero-pre-cut-click users.

**Gate.** ADD in MEAN form on P4 with the staircase; also the "any-click" version h_i^{any} (includes own clicks) as a
control: if h^{any} passes and h^- does not, it is item CTR (dead) and the arm closes. Robustness: prior x0.5 / x2, and
n_i >= 10 vs >= 30 in the MoM.

If C fails at step (1)-(2), the cheaper label-free sibling is the **sampler-regime deviation** D_e = mean_i log(1 + n_i) -
(the user's shrunk mean of that over their pre-cut slates): an exploration slate for a user who usually gets exploit slates.
Same gate; expect <= +0.00002; not proposed as a main arm because its has-click link is unmeasured.

## 4. Shared recipe (laptop, < 10 min each from data/train.npz)

```
T0 = 1737331200; C4 = T0 + 4*86400 (val); C7 = T0 + 7*86400 (final)
o = argsort(r_ev, stable); hc = r_click[o].reshape(-1, 10).max(1)         # event has-click
pre = e_ts < cut; strata flags from (r_ev, r_item, h_off/h_item) [A], from (e_user, e_ts) sorted [B], from
   (r_ev, r_item, r_click, hc) via bincount over r_item [C]
val: pool va_rowidx -> events r_ev[ri][::10] (same path as tools/loop/mg_r102_bb.py MODE=val);
final: eval.npz e_user / e_ts / r_ev / r_item / h_* with cut C7, col = z[E['r_ev']] (eval.npz row order, the OFF convention)
pre-filter columns on the laptop: work_c5/r102_bb_val_tau0.npy (R102), work_c5/r101/r101_f24_b14_va.npy (f24 repro, event
   mean over each 10-row block); r95 event mean needs box2_r95m_va.npy (box-results) -> run that corr on box2/box4
```
Per-user strata via np.bincount on (user * 2 + flag); the repeat flag via np.isin on int64 keys ev * 50000 + item against the
history pairs (sum over events of h_off differences ~ a few million pairs). No seeds anywhere: robustness = prior strength
and the stratum threshold (H window / G hours / n_i floor).

## 5. Order and stop rules

1. Run A's and B's excess-variance kills first (2 min each): they decide whether per-user heterogeneity exists at all. If both
   excess variances are <= 0, the whole stratified-R102 family is closed in 5 minutes and only C runs.
2. Then the correlation filters (>= 0.85 with any active offset's event mean = stop), then the box gate on P4.
3. If A and B both survive their filters and corr(A2, B2) >= 0.7, gate the 2x2 cell version once instead of twice.
4. Any passer: final g shrunk by sqrt((P - 0.5) / 0.5) and x0.75 if P < 0.93 (23:06 rule); one carrier per signal (box4's
   joint lesson), so A/B replace or add to R102 but never stack with it at full weight: report the SWAP arm beside the ADD.
5. Honest expectation for the three together: +0.00002..+0.00006 on the harness, i.e. one more P4-sized step at best.
