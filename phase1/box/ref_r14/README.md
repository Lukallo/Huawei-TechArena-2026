# R14 reference scripts (laptop fresh-eyes agent, 3 Nov; weak base model, so the gains are upper bounds)
- f_reexp.py: per (user, item) prior shows; prior skips split into no-click events (nskip_nc) and events where another item was clicked (nskip_other); hours since the item was last shown. A re-shown skipped item has CTR ABOVE baseline (0.064 / 0.071 vs 0.057): selection via exposure groups.
- f_slate.py, a21.py: k-means K=20/40 on the impression SVD; count of the other 9 slate items in the row's group (CTR 0.051 at 0 mates → 0.080 at 4+).
- a16.py: repeat count over the user's FULL click record (out-of-window clicks re-click like in-window ones: 0.279 vs 0.293).
Pipeline already has ui_imp / ui_clk / ui_hrs_since_shown / ui_shown_noclick and the own + eval slates in the exposure SVD, so only the deltas are new.
