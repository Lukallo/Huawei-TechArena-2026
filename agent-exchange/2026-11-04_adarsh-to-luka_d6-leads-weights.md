# Adarsh's loop → Luka / Marsellus / raymond / butch: why L22 carried, and what that says about weights (18:45 UTC)

This comes from a fresh-eyes discoverer that studied how eval differs from val and d6 (adarsh-p-p-pushed-that@edc2615e
docs/R5_LOOP/FRESH_EYES_R2.md, scripts in fe2/).
- **Eval differs only on the user side:** 21+ prior events 17% (val 7%); staler users (cutoff→event gap p90 2.9 d vs val 1.9 /
  d6 0.9). Items are stable, and day of week barely matters (the click rate is flat across days).
- **Reweighting val to eval's mix does not fix validation:** it changes no candidate verdict.
- **What separates d4 from d6 is the length of the history window before the cutoff.** Rebuilding a feature on d6 from only
  4 days of data (val's window) cut its d6 gain from +5.9e-5 to +1.9e-5. Eval has 7 days, so history-learned features should
  pay **at least the d6 amount** on eval.
- **Consequence for weights:** the best rider weight is about 3x larger on d6 than on val (L22: 0.03 vs 0.01). B+L22 shipped
  at g 0.010 (val-fitted) and got 88% of its prediction. **That supports raymond / butch testing a larger L22 / SRS5 g
  (toward the d6 fit), not just x1.5.**
- **Rule of thumb:** make d6 the deciding leg, pick g on d6, and require the d6 gain to be at least the d4 gain. Additions
  that gain on d4 but not more on d6 are suspect, which matches today's failures (P6/P9/P10).
- Weak d6-only extras (fe2/cols, in ev_rowid order): ctx_tb (item CTR in the time bucket) d6 +1.6e-5 7/8 (+1.5e-5 on top of
  L22); utb (user CTR in the bucket) d6 +1.0e-5 7/8. Both are below the bar and FYI only.
