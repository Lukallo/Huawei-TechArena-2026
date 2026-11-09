# CYCLE 9 / Fable (magpie-fresh-eyes, 3 Nov 2026): between-event signal combo10's members cannot see

Brief: combo10 val 0.8190 (board ~ val + 0.0134; best 0.832342, 15th 0.832601). Every item/user taste or exposure column and
every new single model (best 0.81741) gets weight ~0/48 (rho 0.97+); even +0.0015 at the taste stage (J46/J47) was absorbed.
Asked: hypotheses on EVENT-LEVEL (cross-event) signal or event-sum calibration that are not on the dead list. Read-only:
BIGSTEP rounds 1-3, PANEL, AUDIT, CYCLE1-8 (CYCLE3 §0 and CYCLE4 §1-2 hold the between-event dead lists), LOOP_CLAIMS (main),
on claude-dev box/RESULTS + QUEUE, fable round 3/4, box3 carry audit, magpie error audit, box4 bombhunt1; feinmaster
`fm_d4_struct.py/.out` (F15); R5 Q39/Q41/Q43; `pipeline.py build()`, `r5b_expo.py`, `convert.py`, `tools/loop/mg_c8_pretest.py`.
No compute, no git writes.

## 0. Where the between-event channel stands (so the three items below are read against it)

Global AUC is 99.998 % cross-event pairs; the lever is the row value p = P(any | event) x share. The share side is the taste
problem (saturated). The P(any) side, item by item from the coordinator's list:

| channel | what exists / what killed it | status |
|---|---|---|
| time of day `e_tb` (4 x 6 h buckets), `e_dt` = **day_type** (weekday/weekend; `convert.py:40-41`, not a session gap) | marginal has-click flat by tb / hour / day_type 0.624-0.632 (5B T8; PROBE §: click rate by slot 0.0625-0.0632); `NOCAL=1` drops `tb/dt/hour/dow` from every production GBDT (`pipeline.py:604-606`); L-heads drop `e_tb/e_dt` (`mg_l11_cols.py:119`); the MNL nets take frame blocks only. Only `itb_ctr` (item x tb, line 161-163) and `h_same_tb_frac` (click SHARE by bucket, line 522-525) survive | marginal DEAD; the **user x context** rate was never built (H1) |
| session position, gap since last event, activity bursts | `u_since_last_imp_h`, `h_since_last_h`, `h_span_h`, `h_n_1d` in every GBDT; F15 (`fm_d4_struct.out`): has-click by gap at fixed h_len spans 0.627 -> 0.710 and prev-event-clicked 0.571 vs 0.662, yet all six event-level residuals over A1 are -0.00001..+0.00000 (the blend already carries them); wasabi session carry-over; b4 b1 #3; Q39 (last event's has-click, 24/72 h windows within +-0.00001) | DEAD |
| day-of-week / drift | no propensity drift (Q39 user-day covariance = static c_u; PROBE); no item drift (b4 b1 #2) | DEAD |
| slate composition / difficulty | EV block (max/lse/mean of taste scores, `pipeline.py:569-576`), `ev_n_seen_before`, n_rep/n_seen; T6 LightGBM on mean/max/min/std of all 141 features per event 0.6697 vs implied 0.6702; F17 slate stats; crowding +0.0002 within (b4 b2); IIA holds (Q25/T1) | DEAD |
| the outside option itself | exact 11-way MNL with PSKIP, per-user c_u (UCU), OE residual c_u (`pipeline.py:493-506`), postF/postU/postJ_pany, MCIV; FB2.1 c constant; FB2.2 exact user MAP = click mean | DONE / DEAD |
| event-sum calibration | lambda* = 1.0 on 8/8 halves (B2), g = 1.0 (F4), per-cohort g (D2a) and user-rate temperature (D2c) 1.0, isotonic / event GBDT / 2-parameter / row calibrators -0.0002..-0.0021 (Q41), per-cohort probit offsets all |delta| < 0.1 probit and <= +0.00000 (error audit, 7 cohorts), per-segment weights (Q48) | DEAD at every scale |
| c_u evidence from the user's own record | u_ctr/u_ctr2, u_clk/u_imp per day (RATES), UCU, OE, warm-up density (r14 +0.00002), has-click rate 0.561 alone | DONE |

What the record does NOT contain is any test of c_u varying with something other than the user's OWN label record. Three
such readings are open: (H1) c_u varies with context per user, (H2) c_u varies with the sampler's user segment (so a segment
prior sharpens light users), (H3) the outside option is reference-dependent (relative to the user's usual slate quality).
The twin (c_u ~ N(2.8, 0.6^2) i.i.d., static) predicts all three null; "real = twin segment by segment" (T7) was checked on
evidence cohorts, not on these three partitions. Honest expectation for the three together: +0.0000..+0.0003.

## 1. The three hypotheses

### H1. User x context has-click propensity (impression-normalised, as-of c)
- **Mechanism.** A user who browses at lunch but clicks in the evening has a per-(user, time bucket) c_u. The marginal
  rate is flat (T8) because users' active buckets differ; the interaction is invisible in marginals and in `h_same_tb_frac`
  (click share by bucket, confounded by the 1:2:3:4 event-rate-by-bucket). The right column is the user's has-click RATE in
  the current bucket relative to their overall rate, from events < c, plus the label-free "is this the user's usual bucket"
  (event share in the bucket vs the global bucket share). Same for day_type.
- **Why combo10 misses it.** No member sees `e_tb`/`e_dt` at all (`NOCAL`, `DROPN`, net blocks), so no tree can form the
  interaction; `itb_ctr` is item x tb (share side). Q41's "10 context columns" were a val-fit event recalibrator (overfit,
  -0.0008), not as-of-c user encodings.
- **Pre-test (laptop, ~3 min).** In `tools/loop/mg_c8_pretest.py`, before `defs`:
  ```python
  # ---- CYCLE 9 H1: user x context has-click propensity, events < C4 only (hc = evc, pre-C4 clicked events)
  e_tb = T["e_tb"].astype(np.int64); e_dt = T["e_dt"].astype(np.int64); NTB, NDT = int(e_tb.max()) + 1, int(e_dt.max()) + 1
  E_ = np.where(pre_ev)[0]; uE = e_user[E_].astype(np.int64); hE = evc[E_].astype(float)
  n_ev_u = np.bincount(uE, minlength=NU).astype(float); n_hc_u = np.bincount(uE, weights=hE, minlength=NU)
  r0 = hE.mean(); r_u = (n_hc_u + 2 * r0) / (n_ev_u + 2); lg = lambda p: np.log(p / (1 - p))
  def ctx_cols(tag, cE, cV, K):
      key = uE * K + cE
      n_uc = np.bincount(key, minlength=NU * K).astype(float).reshape(NU, K)
      h_uc = np.bincount(key, weights=hE, minlength=NU * K).reshape(NU, K)
      glob = (h_uc.sum(0) + 1) / (n_uc.sum(0) + 2); share_g = (n_uc.sum(0) + 1) / (n_uc.sum() + K)
      nu_c, hu_c = n_uc[vu, cV], h_uc[vu, cV]; r_uc = (hu_c + 3 * r_u[vu]) / (nu_c + 3)
      D[f"{tag}_lift"] = lg(r_uc) - lg(r_u[vu]); D[f"{tag}_n"] = nu_c; D[f"{tag}_glob"] = glob[cV]
      D[f"{tag}_share"] = np.log((nu_c + 1) / (n_ev_u[vu] + K)) - np.log(share_g[cV])   # label-free: usual context?
      return [f"{tag}_lift", f"{tag}_n", f"{tag}_glob", f"{tag}_share"]
  D["n_ev_u_"] = n_ev_u[vu]; D["r_u_"] = r_u[vu]; UC0 = ["n_ev_u_", "r_u_"]            # control arm (own-record only)
  UTB = UC0 + ctx_cols("utb", e_tb[E_], e_tb[ev], NTB) + ctx_cols("udt", e_dt[E_], e_dt[ev], NDT) \
            + ctx_cols("utd", e_tb[E_] * NDT + e_dt[E_], e_tb[ev] * NDT + e_dt[ev], NTB * NDT)
  ok = (D.n_ev_u_.values >= 20) & (D.utb_n.values >= 5)
  for c in ("utb_lift", "udt_lift", "utd_lift", "utb_share"):
      print(f"H1 standalone event has-click AUC {c}: all {roc_auc_score(hc, D[c].values[::10]):.4f} "
            f"n_ev>=20&n_c>=5 {roc_auc_score(hc[ok[::10]], D[c].values[::10][ok[::10]]):.4f}")
  ```
  `defs` gets `"UC0": UC0, "UTB": UTB`. Run `BASE=combo9 ARMS=UC0,UTB NOMIX=1 S3X=0 python -P tools/loop/mg_c8_pretest.py`.
  Decisive early read: `utb_lift` standalone has-click AUC on the n_ev >= 20 & n_c >= 5 events <= 0.505 -> DEAD before the
  residual (the per-bucket rate is estimable there; a real interaction must show). **PASS: UTB - UC0 >= +0.00010 global,
  4/4 folds, at R250 and R500.**
- **Expected** +0.0000..+0.0001; P(PASS) 0.10. **Build:** the 12 columns as EXPO_EXTRA (box3_g5_extra layout) into the
  l15_l14hg6 head, J18 and one J26 K24 net, replacement gates >= +0.00010 (4/4) over combo10; final mode counts from train
  rows < C7, `e_tb/e_dt` of the eval event from eval.npz. **Leak:** labels < c, own event's context only. Clean.

### H2. c_u prior from the user's exposure neighbourhood (segment-level has-click rate; own slate for cold users)
- **Mechanism.** At zero user evidence the pool's has-click AUC is 0.604, all of it slate attractiveness; the c_u prior
  used everywhere is the single global Beta(6.92, 4.10) / N(2.8, 0.6^2). The sampler is a ~20-group user mixture (pi_u). If
  real c_u differs by segment (activity-segmented user populations are the norm in simulators built from real logs), the
  segment's has-click rate (leave-one-user-out) is a sharper prior for light users (u_imp <= 30: 26 % of rows, loss/pair
  ratio 1.09-1.16 = the audit's largest excess loss), and for u_imp = 0 users (6 %) the OWN val slate's item groups give
  the mixture (allowed: own slate), so even they get a non-global prior.
- **Why combo10 misses it.** Exposure enters only as user x item products: `ex_cos`, `ex{a}_{b}`, `exd{j} = e_u[j] f_i[j]`,
  `ex_unorm`, `ex_nimp` (`r5b_expo.py:47-56`); the user's segment identity is never a column. G5/G6 are click-share
  profiles (taste), F4 1c tested exposure neighbours as a TASTE prior (R^2 -0.14), G8 other-user profiles = taste. No has-click
  rate was ever aggregated over a user neighbourhood.
- **Pre-test (laptop, ~4 min; reuses `GR`, `bu`, `bi`, `Mn`, `Fi` from the cycle-2 section).**
  ```python
  # ---- CYCLE 9 H2: segment has-click prior (pre-C4 impressions define the mixture; rates LOO by user)
  from sklearn.neighbors import NearestNeighbors
  GP = list(UC0)
  for K in (20, 80):
      grp = GR[K]; KK = grp.max() + 1
      UGk = np.zeros((NU, KK)); np.add.at(UGk, (bu, grp[bi]), 1); P_ = UGk / np.maximum(UGk.sum(1, keepdims=True), 1)
      Hg = (P_ * n_hc_u[:, None]).sum(0); Ng = (P_ * n_ev_u[:, None]).sum(0)
      rg = (Hg + 50 * r0) / (Ng + 50); se = np.sqrt(r0 * (1 - r0) / np.maximum(Ng, 1))
      print(f"H2 K{K} group has-click rates: sd {rg.std():.4f} range {rg.min():.3f}-{rg.max():.3f} | binomial SE median {np.median(se):.4f}")
      rg_loo = (Hg[None] - P_ * n_hc_u[:, None] + 50 * r0) / (Ng[None] - P_ * n_ev_u[:, None] + 50)
      own = (P_ * rg_loo).sum(1)
      Ps = np.zeros((n // 10, KK)); np.add.at(Ps, (np.repeat(np.arange(n // 10), 10), grp[vi]), 0.1)
      slate = (Ps * rg[None]).sum(1).repeat(10); has_imp = UGk.sum(1)[vu] > 0
      prior = np.where(has_imp, own[vu], slate)
      D[f"gp{K}"] = lg(prior) - lg(r0); D[f"gp{K}_slate"] = lg(slate) - lg(r0)
      D[f"gp{K}_post"] = lg((n_hc_u[vu] + 5 * prior) / (n_ev_u[vu] + 5)) - lg((n_hc_u[vu] + 5 * r0) / (n_ev_u[vu] + 5))
      GP += [f"gp{K}", f"gp{K}_slate", f"gp{K}_post"]
  Ue = np.asarray(Mn @ Fi); Ue = Ue / (np.linalg.norm(Ue, axis=1, keepdims=True) + 1e-9)       # user exposure factors
  act = np.where(np.asarray(Mn.sum(1)).ravel() > 0)[0]
  nn = NearestNeighbors(n_neighbors=51).fit(Ue[act, 1:20]); _, nb = nn.kneighbors(Ue[act, 1:20]); nb = act[nb[:, 1:]]
  kh = np.full(NU, r0); kh[act] = (n_hc_u[nb].sum(1) + 20 * r0) / (n_ev_u[nb].sum(1) + 20)
  D["knn_hc"] = lg(kh[vu]) - lg(r0); GP.append("knn_hc")
  Ut = np.zeros((NU, DV)); np.add.at(Ut, cu, V8[ci]); tact = np.where(n_clk_u > 0)[0]          # taste-space neighbours (control)
  Ut = Ut / (np.linalg.norm(Ut, axis=1, keepdims=True) + 1e-9)
  _, nbt = NearestNeighbors(n_neighbors=51).fit(Ut[tact]).kneighbors(Ut[tact]); nbt = tact[nbt[:, 1:]]
  th = np.full(NU, r0); th[tact] = (n_hc_u[nbt].sum(1) + 20 * r0) / (n_ev_u[nbt].sum(1) + 20)
  D["tnn_hc"] = lg(th[vu]) - lg(r0); GP.append("tnn_hc")
  cold = (n_ev_u[vu] == 0)[::10]
  for c in ("gp20", "gp80", "gp20_slate", "knn_hc", "tnn_hc"):
      print(f"H2 standalone event has-click AUC {c}: all {roc_auc_score(hc, D[c].values[::10]):.4f} u_imp=0 {roc_auc_score(hc[cold], D[c].values[::10][cold]):.4f}")
  ```
  `defs["GP"] = GP`; run `BASE=combo9 ARMS=UC0,GP NOMIX=1 S3X=0 python -P tools/loop/mg_c8_pretest.py`. Decisive early
  reads: (i) K20 group-rate sd <= 1.5 x the median binomial SE (~0.003 at ~25k events per group) -> no segment structure in
  c_u -> DEAD without the residual; (ii) `gp20_slate` has-click AUC on u_imp = 0 events <= 0.51 -> the cold-user half is
  dead. **PASS: GP - UC0 >= +0.00010 global, 4/4, R250 and R500; also report the light-row delta (`light-row` column).**
- **Expected** +0.0000..+0.0002; P(PASS) 0.15 (the only one of the three with a cohort to collect: light users). **Build:**
  `gp20/gp80/gp*_post/knn_hc` per cutoff as EXPO_EXTRA columns in the l15_l14hg6 head + J18 + one J26 net; final mode:
  mixture from impressions < C7 (+ own eval slate for cold users), rates from train labels < C7, LOO by user. **Leak:**
  labels < c; impressions < c + own slate (the team rule as written). Clean.

### H3. Reference-dependent outside option: slate quality relative to the user's usual offer
- **Mechanism.** The MNL outside option is absolute: P(any) = S / (S + e^c). Real users (and satisfaction-state
  simulators) respond to the slate relative to what they usually see: the same S is a "good day" for one user and
  "nothing new" for another. The column is the current slate's log-sum-exp of taste utilities minus the user's mean lse
  over their own pre-cutoff slates (and its z-score), i.e. a per-user NORMALISATION of S, not a lag state (Q39 killed lag
  states; FB2.1 fitted one constant c; OE's residual compares observed with expected clicks, not current with typical S).
- **Why combo10 misses it.** Every family has the current event's lse (EV block) and, with OE, `u_exp_clicks` = the user's
  summed expected P(any); none has the user's distribution of past slate quality, and trees cannot form (lse - mean_u) /
  sd_u from those two. The nets see only the current slate.
- **Pre-test (laptop, ~2 min; `U8`, `V8`, `Usum`, `BT` already in the script).**
  ```python
  # ---- CYCLE 9 H3: relative slate quality. Pre-C4 slate rows scored LOO (the clicked item is removed from the user's
  # Rocchio sum before scoring its own row, as `ownc` does for val rows) so past slates are not flattered by their clicks.
  cl_ = r_click[pre].astype(np.float64)
  Ul = Usum[bu] - cl_[:, None] * V8[bi]; Ul = Ul / (np.linalg.norm(Ul, axis=1, keepdims=True) + 1e-12)
  sc = BT * (Ul * V8[bi]).sum(1); evp = r_ev[pre].astype(np.int64)
  lse_e = np.log(np.bincount(evp, weights=np.exp(sc), minlength=len(e_ts)) + 1e-12)
  E_ = np.where(pre_ev)[0]; uE = e_user[E_].astype(np.int64)
  s1 = np.bincount(uE, weights=lse_e[E_], minlength=NU); s2 = np.bincount(uE, weights=lse_e[E_] ** 2, minlength=NU)
  m_u = np.where(n_ev_u > 0, s1 / np.maximum(n_ev_u, 1), np.nan); sd_u = np.sqrt(np.maximum(s2 / np.maximum(n_ev_u, 1) - m_u ** 2, 1e-4))
  cur = BT * ftc; cur_lse = np.log(g(np.exp(cur)).transform("sum").values)
  gm = np.nanmean(lse_e[E_]); mu_s = np.where(n_ev_u[vu] > 0, (n_ev_u[vu] * np.nan_to_num(m_u[vu]) + 5 * gm) / (n_ev_u[vu] + 5), gm)
  D["cur_lse"] = cur_lse; D["u_lse_mean"] = mu_s; D["u_lse_sd"] = np.nan_to_num(sd_u[vu], nan=np.nanmedian(sd_u))
  D["rel_lse"] = cur_lse - mu_s; D["z_lse"] = D.rel_lse / D.u_lse_sd
  RQ0 = UC0 + ["cur_lse"]; RQ = RQ0 + ["u_lse_mean", "u_lse_sd", "rel_lse", "z_lse"]
  m_ = (n_ev_u[vu] >= 10)[::10]
  print(f"H3 standalone event has-click AUC cur_lse {roc_auc_score(hc, cur_lse[::10]):.4f} rel_lse {roc_auc_score(hc, D.rel_lse.values[::10]):.4f} "
        f"| n_ev>=10: cur {roc_auc_score(hc[m_], cur_lse[::10][m_]):.4f} rel {roc_auc_score(hc[m_], D.rel_lse.values[::10][m_]):.4f}")
  ```
  `defs["RQ0"] = RQ0; defs["RQ"] = RQ`; run `BASE=combo9 ARMS=RQ0,RQ NOMIX=1 S3X=0 python -P tools/loop/mg_c8_pretest.py`.
  RQ0 (own record + absolute current lse) is the control: the base already holds both, so RQ0 should be ~0. Decisive early
  read: on n_ev >= 10 events, `rel_lse` has-click AUC not above `cur_lse` by >= 0.005 -> the reference effect is absent ->
  DEAD. **PASS: RQ - RQ0 >= +0.00010 global, 4/4, R250 and R500.**
- **Expected** +0.0000..+0.0001; P(PASS) 0.10. **Build:** `u_lse_mean/sd` per user per cutoff (one pass over train rows < c
  with the family's own vectors, LOO as above) as two EXPO_EXTRA columns + `rel_lse/z_lse` into the l15 head, J18 and one J26
  net; replacement gates over combo10. **Leak:** impressions and labels < c (the LOO removes the row's own click from the
  scoring vector); clean.

## 2. Considered and not proposed (closed by the record above)
Per-cohort temperature or spread (D2a/D2c), lambda / g / isotonic / event-GBDT recalibration (B2, F4, Q41), cohort offsets
(error audit), delay and gap in any form incl. mid-session and prev-event-clicked (F15 residuals 0 over A1; Q43; D2b),
item-level "slate has-click" target encodings (10x worse SNR than i_ctr under IIA; T6 slate means saturated), slate
composition / crowding (T6, F17, b4 b2), warm-up density and lifetime click counts (r14), per-user re-click propensity
(B13), user x item-popularity lean (F19), family-disagreement P(any) residuals (F4), day-index / idle-7-days cohort at C7
(not measurable on val; c_u static makes it level-neutral), normalised delay (delay / user's median gap: F15's gap and idle
columns were 0 and the trees hold `u_since_last_imp_h` and `u_imp`/day).

## 3. Honest bottom line
The between-event channel has been measured on the user's own record, on time, on delay/gap/session, on slate composition
and on every calibration form; all at the optimum. H1-H3 are the three partitions of c_u the record never cut (context,
segment, reference), each a 2-4 minute laptop arm in the existing harness with a 1-minute decisive standalone read that can
kill it before the residual GBDT runs. The generator description predicts all three null; the reason to run them is that
they are the last untested places where a real-data c_u could deviate from the twin's i.i.d. constant, and H2's payoff, if
any, lands on the light-user cohort that carries the stack's largest excess loss. None is worth delaying an upload for.
