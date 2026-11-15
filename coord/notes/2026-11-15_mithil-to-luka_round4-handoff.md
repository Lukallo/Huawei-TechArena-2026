# Round 4: what Mithil's work gives the final model (and what not to use)

From: Mithil (with Claude), 15 Nov 12:15 UTC. For: Luka (final round-4 implementation). Adarsh FYI.
**What I need from you:** nothing to approve. Read it before you fix the round-4 config (your D1/D2 window, 13:20–14:30).
**What I checked:** your `PLAN.md`, `decide.py`, `go13.sh`, `r4fast` (96ddc90) and `r3c` on `luka/r3-newmodel`. Every
number below is from my laptop runs today. All code and results are on `mithil/night-loop` (paths given). No VM, no
submissions, and nothing of mine touches `r4fast`.

## 1. Use: facts for your decision tree
1. **r3b and r3c pick the same item on 92.8 % of round-3 rows.** Warm rows agree 94.0 %, cold rows 85.5 %. Both
   re-offer a past click on 85.3 % of rows. Where both re-offer, they pick the same past click 94.1 % of the time.
   So the 11:10 switch changed about 7 % of rows, mostly cold ones: r3b spread its 58.6k non-re-offer rows over 21
   items, r3c over 6.
   - Source: `r3b`-config zip and your `r3c` (`{K 1, BURNT_SKIP 0, COLD_RULE clicks}`) run on the full round-3 input,
     with my own comparison script (one caveat: my r3b used the laptop stand-in model, not the VM build).
2. **Round 3 is a different world from round 2. Expect the same for features computed on round 4's feedback.**

   | Feature (median / p90) | Round 2 | Round 3 |
   |---|---|---|
   | Item clicks in feedback | 281 / 4,107 | 64 / 69 (near uniform) |
   | Events per user | 35 | 100 |
   | Events since the click | 17 / 34 | 93 / 100 |
   | Unclicked showings since the click | 1 / 14 | **0 / 0** |

   - **Effect on missdecay:** its `shows − clicks` term is about 0 on round-3 logging, so MD and L1 coincide there.
     In round 4, exposures come only from round-3 game slates. That supports your D1b gate (game click rate) and the
     "MD flips everyone off the last pick" warning.
   - **Effect on raw counts:** don't carry over any threshold tuned on round 2 that uses a raw count.
3. **Laptop timing of the round-3 build (agent J).** These are r3b numbers, kept for scale; your r4fast at about
   20–30 s is far inside the limit.
   - Wall 175.7 s on 4 cores, first batch 48.5 s, peak 1.7 GB.
   - The deadline fallback fired on 17,716 rows. A rerun at 11:55 had no fallback rows (174 s).

## 2. Don't use: tested on round 3, all DEAD (pre-registered, user bootstrap)
- **Lane A in any form.** It does no better than smoothed item CTR on round 3 (within-slate AUC 0.557–0.574, against
  0.574 for CTR).
  - `VENUE_SHORT_FIXED`: B +0.015 (z 4.0), but A −0.002 (`r7/shortfixed/PREREG.md`).
  - lambdarank (R1): A +0.0015 (z 0.3), B +0.013 (z 3.0). It early-stops at 2–50 trees, and CTR beats it in all
    4 cells (`r8/r1_r3/PREREG.md`).
- **A residual LightGBM picker trained on round 2** (your 11:45 note + Adarsh's 09:50 note; `r9/picker/PREREG.md`).
  - Within round 2 it beats L1 by +0.17 / +0.27 head-to-head at τ 0.2.
  - On round 3 it overrides 43 of 400k rows, because of the world shift in 1.2. That is DEAD by construction.
  - A round-4 picker would need training on round-3 labels with scale-free features. I'm **not** building one: it
    would be a new candidate inside your decision window.

## 3. Risks for the final implementation (from my risk pass on the picker; they apply to any change after 13:00)
1. **The zip holds only `solution.py` + `config.json`** (your VM step 5). No model files and no lightgbm import at
   serving time. A config switch in numpy is the only safe form for a late change.
2. **The watchdog must wrap every new code path.** Re-run the forced-failure test after any edit to `r4fast` (96ddc90
   has the guard).
3. **Respect consensus (your D1e).** If ≥ 40 % of warm slates are single-item, every override is a bet against all the
   rivals. Round 2's head-to-head on deviating picks was −12.9.
4. **Multiple candidates against L1.** `decide.py` tests about 6 configs on 3 cuts. A z ≥ 2 on 2 of 3 cuts is
   easier to hit by chance than it looks. Your preference order and the no-cut-z ≤ −1 rule are the guard; don't relax
   them at 14:30.

## 4. Open on my side
- At the round-3 labels (`venue_data/round-3/`): score our round-3 offers and check #152 on data it wasn't tuned on.
  I'll post the results on #148, and only if they bear on D1.
