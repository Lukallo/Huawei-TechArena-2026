# Fresh eyes R2: how eval differs from val, and what pays on eval-like rows

Outside view, formed from the data only (no team docs read). Scripts in `fe2/`.

## 1. How eval differs (label-free, event level; fe2/r2_feats.py, fe2/r2_compare.py)

Cutoffs: val = day 4 (Fri), d6 = day 6 (Sun), eval = day 7 (Mon). Train covers days 0-7 exactly; eval spans days 7-14.

| axis | va (d4) | d6 | eval |
|---|---|---|---|
| gap cutoff->event, days p50 / p90 / mean | 0.63 / 1.92 / 0.85 | 0.47 / 0.87 / 0.48 (capped at 1d) | 0.70 / 2.93 / 1.20 |
| days since user's last event p50 / p90 | 1.09 / 3.26 | 0.82 / 2.43 | 1.31 / 5.04 |
| days since last history click p50 / p90 | 1.56 / 5.51 | 1.02 / 3.99 | 1.77 / 7.16 |
| prior events 0 / 1-5 / 6-20 / 21+ | .060 / .474 / .393 / .074 | .017 / .262 / .519 / .202 | .027 / .336 / .463 / .174 |
| history clicks p50 (cap 20); zero-history | 14; 1.2% | 20; 0.6% | 15; 1.3% |
| day of week | Fri 73%, Sat 19%, Sun 8% | Sun 100% | Mon 67%, Tue 17%, Wed 7%, Thu-Sun 9% (97% weekday) |
| hour of day | flat, p50 12 | p50 11 | flat, p50 12 |
| slate item popularity / CTR prior / 24h popularity | 4.56 / .0609 / 3.19 | 4.97 / .0615 / 3.20 | 5.12 / .0616 / 3.19 |
| new items in slate | 0 | 0 | 0 |

Item side is stationary (no new items, slate popularity mix flat once you account for the longer count window).
The shift is all user side: eval has (a) more prior events than val (like d6), and (b) a much longer tail of staleness
(gap, time since last event/click) than either leg; d6 cannot represent gap > 1 day at all; ~10% of eval has gap > 2.9 d.

Domain classifier eval-vs-leg on [log nprior, nhist, gap, d_last_ev, d_last_clk, hour] (fe2/r2_weights.py, shuffled 4-fold):
va AUC 0.810 (top gains: nprior, gap, d_last_ev), d6 AUC 0.719 (almost all gap). Weights p/(1-p) clipped at q99: ESS va 41%, d6 89%.

## 2. Base under an eval-mimicking view (fe2/r2_seg.py)

P5 val AUC plain 0.81935, eval-weighted 0.83005. d6 base (lev2_d6base_v3) 0.83948 plain, 0.84147 weighted.
P5 AUC by segment (val): rises with prior events (0: .750, 1-2: .786, 3-5: .815, 6-10: .834, 11-20: .848, 21+: .857)
and falls with staleness (gap <0.25d .837 ... 1-2d .803, 2d+ .793; last event 4d+ ago .782). nhist 0: .583.
Eval is pulled both ways: more heavy users (good) and more stale users (bad, and out of support on d6).

## 3. Tests (gate: fe2/r2_gate.py; rider unless stated; mean delta, folds positive/8)

Temperature riders z(probit(rank(P5)) * log1p(x)) — does the base need a different slope by staleness/activity?
| col | va | vaW | va gap>=1d | d6 | d6W |
|---|---|---|---|---|---|
| x = gap | +4e-6 7/8 | +4e-6 6/8 | +6e-6 6/8 | -3e-6 0/8 | -5e-6 0/8 |
| x = nprior | +2.0e-5 7/8 | +3.2e-5 6/8 | +4e-6 6/8 | -3e-6 4/8 | -7e-6 1/8 |
| x = nhist | +9e-6 5/8 | +7e-6 5/8 | +7e-6 6/8 | -4e-6 1/8 | -5e-6 0/8 |
| x = days since last event | +8e-6 6/8 | +2.2e-5 6/8 | 0 5/8 | -3e-6 0/8 | -2e-6 2/8 |
Verdict: dead. P5 is already calibrated across activity/staleness segments; the AUC gradient by segment is
irreducible difficulty, not miscalibration.

User-item re-exposure (fe2/r2_ui.py): 1.8% of va rows were shown to the same user before (2.5% eval); clicked-before rows
(1.2%) have CTR .31 and P5 already ranks them at mean pct .94. Not tested further.

Residual booster (fe2/r2_stack.py stk_all): LightGBM on top of init = LR(probit P5), features = gap, last event/click
age, nprior, nhist, hour, user click rate, item pop/CTR (all + 24h), item last-click age, slate-demeaned versions,
user-item exposure. Trained on va (OOF), applied to d6 out of time.
stk_all: va -3e-6 3/8 | vaW -1.8e-5 0/8 | va gap>=1d +8e-6 5/8 | d6 -9e-6 0/8. Dead: P5 already has every count/popularity signal.

Event-level raw features as riders (raw gap, days since last event): all within +-2.4e-5, 0/8 on va; dead.

### Does the eval-weighted view (vaW) reproduce the d6 picture? Team candidates re-gated (fe2/r2_pool.py)
| candidate | va | vaW | va gap>=1d | d6 | d6W |
|---|---|---|---|---|---|
| lev2_L22_s0_k10 (rider) | +1.3e-5 5/8 | -1.2e-5 2/8 | -3.0e-5 4/8 | +1.46e-4 7/8 | +1.43e-4 7/8 |
| lev2_L22_s1_k40 (rider) | +0.9e-5 4/8 | -0.4e-5 3/8 | -3.3e-5 0/8 | +1.39e-4 7/8 | +1.39e-4 7/8 |
| lev2_L22_s2_k20 (rider) | +1.5e-5 5/8 | +1.1e-5 5/8 | -1.2e-5 4/8 | +1.36e-4 8/8 | +1.06e-4 6/8 |
| lev2_L22_s0_k20_clk (rider) | +1.5e-5 6/8 | -0.3e-5 6/8 | +3.1e-5 6/8 | +7.8e-5 7/8 | +7.4e-5 7/8 |
| box1_j6n16 (family) | +0.8e-5 4/8 | +1.8e-5 5/8 | -1.7e-5 0/8 | +3.1e-5 7/8 | +2.8e-5 7/8 |
| lev2_L22B30 / L22bag4 (family) | w=0 | w=0 | w=0 | +8.8e-5 / +7.3e-5 5/8 | +1.0e-4 / +8.8e-5 6/8 |
Reweighting day-4 rows to eval's row mix does NOT recover the d6 gains, and d6W ~= d6. So the val/d6 gap is not
about which users are in the rows. It is about how much history exists before the cutoff (next section).

### Impression-graph embeddings (fe2/r2_svd.py): SVD (k=48) of tf-idf user x item IMPRESSION matrix before cutoff
Standalone AUC va / d6: cos(cand, own history clicks) svimp_h .588/.592; cos(cand, user's past impressions) svimp_u
.557/.572; cos(cand, rest of slate) svimp_slate .541/.544. Same from click matrix: svclk_h .542/.560, svclk_u .535/.556.
| col | va | vaW | va gap>=1d | d6 | d6W |
|---|---|---|---|---|---|
| svimp_h | -0.7e-5 2/8 | -1.7e-5 0/8 | -3.5e-5 0/8 | +5.9e-5 7/8 | +6.4e-5 6/8 |
| svimp_slate | -1.0e-5 0/8 | +1.4e-5 5/8 | -3.8e-5 0/8 | +2.0e-5 7/8 | +2.2e-5 7/8 |
| svclk_h | -1.3e-5 0/8 | -1.5e-5 0/8 | +1.9e-5 4/8 | 0 0/8 | -0.8e-5 0/8 |
| svclk_u | -0.8e-5 0/8 | -2.1e-5 0/8 | -2.7e-5 0/8 | -0.8e-5 0/8 | -1.1e-5 0/8 |

**Data-volume test (the key result).** Rebuild the d6 embedding from only days 2-6 (4 days, the same volume val has
at its day-4 cutoff), same d6 rows and base: svimp_h d6 +5.9e-5 -> +1.9e-5 (5/8); svimp_u -> +1.8e-5.
Two-thirds of the d6 gain disappears when the pre-cutoff window shrinks to val's 4 days. So signals learned from history
get stronger with the length of the pre-cutoff window. Day-4 val (4 days) understates them, d6 (6 days) is closer,
and eval (7 days of train) should get at least the d6 gain. That explains why only leads with d6 gain > d4 gain hold up.

**Rider weight grows with the cutoff.** Best full-set rider w (probit + w*z): L22_s0_k10 va 0.01 (+2.1e-5) vs d6 0.03
(+1.52e-4); L22_s2_k20 0.01 vs 0.03; svimp_h 0.01 vs 0.02. Weights tuned on day-4 val are about 3x too small for a
7-day cutoff. Set eval weights from d6 (or larger), not from va.

Variants: svimp_h_k96 va 0 0/8 | vaW -2.8e-5 | d6 +4.1e-5 6/8; recency-weighted / last-click history are weaker
standalone (.583 / .545). **Additivity:** over d6base + L22_s0_k10 (rider w .03), svimp_h -0.7e-5 2/8 and
svimp_slate -0.6e-5 0/8. So the impression embedding is something L22 already captures. Dead as a lead.

### Pre-window clicks in the history columns (fe2/r2_svd.py SVMODES=hc)
History columns go back 14 days before train starts: 518k unique (user,item) pre-window clicks, more than all 432k
in-window clicks. A click-SVD built from the history clicks of train events before the cutoff (deduped on u,i,ts) is
much stronger standalone than one built from in-window clicks: svhc_h .698/.725 (va/d6) vs svclk_h .542/.560.
But over the base: svhc_h va 0 0/8 | vaW -1.3e-5 | d6 +0.9e-5 7/8; svhc_u va 0 | d6 +1.4e-5 6/8. Over
d6base+L22: svhc_h 0 4/8, svhc_u +0.5e-5 4/8. P5 and L22 already carry it. Dead.

### Context-matched item CTR (fe2/r2_ctxctr.py): log smoothed item CTR in the row's time_bucket (or day_type) before the cutoff, minus the overall
ctx_tb d6 +1.6e-5 7/8 (d6W +1.0e-5 6/8); ctx_dt d6 +1.5e-5 6/8. Over d6base+L22: ctx_tb +1.5e-5 7/8,
ctx_dt +1.5e-5 7/8 (additive, but small).
ctx_tb on val: -1.1e-5 0/8 (vaW +1.4e-5 6/8, va gap>=1d -3.7e-5 0/8). Variants (fe2/r2_ctx2.py): ctx_tb with prior 50
gives d6 +1.4e-5 7/8. utb (the user's click rate in the same time bucket vs the user's overall rate, an event-level column) gives va 0 3/8 |
vaW 0 | d6 +1.0e-5 7/8 (d6W +2.0e-5 7/8), and +1.1e-5 6/8 over d6base+L22. itbpop (the item's share of impressions in the bucket):
d6 -0.6e-5 0/8. ctxu = z(ctx_tb)+z(utb): va -0.3e-5 | d6 0 0/8 (in this gate's w grid, step .01, w collapses to 0;
r8_gate uses step .005).

Stationarity checks: event click rate by train day .626-.632 and by time bucket .627-.632 (flat, so day of week does not
move the base rate). Item popularity day-to-day correlation is .808 at lag 1 and .806 at lag 6 (no drift). Item CTR
day-to-day correlation is .10 -> .06-.08 by lag 5-6 (mostly noise, at most a faint drift). The item side is stationary.

Staleness interaction: z(long-term profile cos) * log1p(days since last event). svhc_uxst va 0 0/8 | gap>=1d -4.1e-5 1/8 |
d6 +0.8e-5 5/8. svimp_uxst va -0.8e-5 0/8 | d6 +0.3e-5 4/8. Dead: on stale rows the base does not under-weight the long-term profile.

## 4. Conclusions

1. **How eval differs:** only on the user side. Eval users have more history before the cutoff than val users
   (21+ prior events: 17% vs 7%) and are staler (gap p90 2.9 d vs 1.9 d on val and 0.9 d on d6, which caps at 1 d).
   Eval is also Mon-Tue (val is Fri, d6 is Sun). Items are stationary and there are no new items. Day of week does not
   move the click rate.
2. **The base is calibrated across these segments.** Its AUC is higher for active users and lower for stale ones, but
   temperature riders, event-level riders and a residual booster on 25 count/popularity/staleness features all
   gate at about 0. Reweighting val to eval's mix (ESS 41%) raises P5's own AUC (.8194 -> .8301). It does **not** change
   the verdicts on candidates, and it does not reproduce the d6 gains.
3. **What separates d4 from d6 is the length of the pre-cutoff window, not which users are in the rows.** Building the same
   embedding from 4 days instead of 6 cuts its d6 gain from +5.9e-5 to +1.9e-5. Best rider w is ~3x larger on d6 than on
   val for L22 and svimp. Eval has 7 days, so collaborative/history-learned signals should pay at least the d6 amount
   there, and day-4 val structurally under-rates them. That fits "the leads that hold up gain more on d6".
   The other side of the same coin: an addition that gains on day 4 but not more on day 6 is probably exploiting
   something that fades as data accumulates (short-window noise or day-4 composition), so treat it as suspect.
4. **Validation that mimics eval:** use the latest cutoff (d6) as the primary leg and **pick weights on d6**. Use
   d6W (fe2/r2_w.npz, gap/activity weights toward eval) as a check. Require d6 gain >= d4 gain. The row-reweighting of
   day-4 val (vaW) is not a substitute, because the shift that matters is the training window.
5. **New signal:** nothing found that the base plus L22 misses at handoff strength. Everything simple is already absorbed:
   counts, popularity, staleness, re-exposure, impression/click SVD, and pre-window history clicks (14 days before train
   starts, 518k (u,i) pairs). The only additive scraps are time-bucket context (ctx_tb, utb, about +1-1.5e-5 7/8 on d6, over
   L22 too). They fail plain val.

## HANDOFF

Nothing passes both legs. Two weak d6-only leads: rider, w around +0.005..0.01. Each is about +1e-5 and fails plain day-4 val.
Use them only if the team accepts the d6-first rule in section 4:
- ctx_tb (item CTR lift in the row's time bucket): fe2/cols/ctx_tb_va.npy (va_rowidx order), fe2/cols/ctx_tb_ev.npy (pool
  ev_rowid order, 529,390), fe2/cols/ctx_tb_d6.npy (box5_d6_rows order). Script: fe2/r2_ctxctr.py.
  Gate: va -1.1e-5 0/8 | vaW +1.4e-5 6/8 | d6 +1.6e-5 7/8 | over d6base+L22 +1.5e-5 7/8.
- utb (the user's click rate in the row's time bucket): fe2/cols/utb_{va,ev,d6}.npy. Script: fe2/r2_ctx2.py.
  Gate: va 0 3/8 | d6 +1.0e-5 7/8 | d6W +2.0e-5 7/8 | over d6base+L22 +1.1e-5 6/8.
Tools: fe2/r2_gate.py (r8_gate logic, reported under va / vaW / va gap>=1d / d6 / d6W), fe2/r2_weights.py (eval-mimic
weights), fe2/r2_addit.py (additivity over d6base + a lever), fe2/r2_feats.py (shift features).
