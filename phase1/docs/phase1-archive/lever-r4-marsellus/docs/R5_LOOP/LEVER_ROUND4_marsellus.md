# LEVER round 4 (marsellus brief): NO PASS; both candidates tested and dead

Hand-in 2026-11-04 ~20:55 UTC, against Marsellus's 21:00 deadline (moved up from 21:30).

## Status
- **No HANDOFF.** Both candidates were built and gated on val here at 20:47 UTC (tests 1-2). Both are dead given
  SRS10c. Box jobs R4-1 / R4-2 are WITHDRAWN.
- Setup check: the val gate here reproduces SRS10c over P5 at +6.01e-5 8/8, w +0.0219 (round 3: +5.99, 7/8).
- Only the val leg ran: no d6 base or d6 rows were available in this container, and Marsellus's rule counts val only.
  They are deliberately separate from Marsellus's 20:41 creative round (P1 policy-informed taste, P2 exposure-twin
  kNN, P3 policy residual), which other sessions own.
- The bar is Marsellus's 20:21 rule: **VAL-backed only, at least +50e-6 on val given SRS10c / L22**, since d6-only
  pieces transferred about 0 on public.

## Tests
| # | Candidate | Status |
|---|---|---|
All on the strict NMF groups (`f6_nmf.py va 0`), k-means seeds 0-2, bag + event centring, val over P5
(`box2_PROBE_P5_va`), 4 folds x 2 seeds. "Given" = base + 0.022 z(SRS10c).

| # | Candidate | alone | given SRS10c | corr with SRS10c | Verdict |
|---|---|---|---|---|---|
| 0 | control: unmodified strict SRS (H1b recipe, 3 seeds) | +4.10e-5 7/8 w +0.019 | -0.60e-5 0/8 | 0.788 | reference |
| 1 | CHOICE-SRS: label rows only from pre-cut events with at least one click | +4.15e-5 7/8 | -0.59e-5 1/8 | 0.787 | DEAD: same as control |
| 2 | HEAVY-LABEL SRS: label rows only from users with at least 13 pre-cut events | +4.07e-5 7/8 | -0.53e-5 0/8 | 0.781 | DEAD: same as control |
| 3 | SLATE-GROUP SRS: item groups from KL-NMF(20) on EVENT x item pre-cut impressions (slate co-exposure, 60 iters), not user x item; ARI 0.013 vs the user-NMF groups | -0.94e-5 0/8 | -0.68e-5 5/8 w<0 | 0.202 | DEAD: the taxonomy that carries signal is how the policy treats USERS, not which items share a slate |

Reading (tests 1-2): changing WHICH labels estimate the segment x group rate does nothing. The column is set by the segment
assignment and the group taxonomy, not by the rate estimator, which matches round 3 tests 8 and 20 (flat in hl, K,
own-slate weight). The next lever in this family would have to change the taxonomy itself, which is what the
creative round's P2 (exposure-twin kNN) does.

## Why these two
- **CHOICE-SRS.** In `f5.py` the lift `c2 / n2` mixes two things: how often a segment clicks at all (event-level
  click propensity) and which group it picks when it clicks. Event-centring the column (round 3 test 9) already
  showed the event-level part is noise at scoring time, but the estimate still carries it. Restricting the label
  rows to events with at least one click turns the lift into a choice share, which is the quantity AUC within
  slates rewards. It is the same exposure taxonomy, so it must be gated GIVEN SRS10c; it should correlate with SRS10c
  but less than 0.99 if the propensity mix matters.
- **HEAVY-LABEL SRS.** Every SRS gain so far is concentrated in heavy users (d6 21+ +27.9 4/4, val [13,21) +19.5),
  and val 21+ is the weak cell (-3.5). Heavy users' labels are the least noisy measurement of segment taste. Using
  only their labels for the segment x group rate, while still scoring every row, tests whether light users' labels
  dilute the lift. Same caveat: gate GIVEN SRS10c, and kill it if the gain is d6-only.

## BOX JOB R4-1: CHOICE-SRS (WITHDRAWN, tested here: dead)
- **Change to `scripts_r8/lev3/f5.py`:** before the `c2 / n2 / cs / cg / cb` lines, keep only pre-cut rows whose
  event has at least one click: `m = np.isin(pev, pev[py > 0])` (pev = the pre-cut event id array that `f5.py`
  loads alongside `pi`, `pu`, `py`), then use `pi[m]`, `pu[m]`, `py[m]` in those five lines. Guard with env `CHOICE=1`
  and name the output `f5ch_*`. Labels are still strictly before the cut, so the leak rule holds.
- **Build:** `CHOICE=1 python f5.py {va|d6|ev} 1 20 SEED 1` for seeds 0-9, then
  `bagc.py <dir>/f5ch_h1_k20 10 lev4_SRSch10c`.
- **Gate:** `g2c.py` given SRS10c at 0.022 (val over P5) and on box4's B+L22 halves with SRS10c swapped in.
  Pass = val given SRS10c at least +50e-6 with at least 7/8 folds positive. Also report corr with SRS10c.

## BOX JOB R4-2: HEAVY-LABEL SRS (WITHDRAWN, tested here: dead)
- **Change to `scripts_r8/lev3/f5.py`:** count each user's pre-cut events (`np.bincount` of user over unique pre-cut
  events), keep label rows with `nev[pu] >= 13` in the same five lines. Env `HEAVYLAB=13`, output `f5hl_*`.
  Segments and centroids are unchanged; only the rate estimate changes.
- **Build and gate:** as R4-1, output `lev4_SRShl10c`. Report the by-activity split with `byact.py` as well.

## Note for the coordinator
- Nothing from this round is in any candidate file. STACK-2 (cb2200b1) and STACK-1 noC2 (a49f39ad) are unaffected.
- Script: the variant is `f5.py` with env `VAR=ch|hl` masking the pre-cut label rows before the rate lines; the
  val-only conditional gate reuses `g2.gate`. Both were run from a scratch copy with `R` patched, not committed.
