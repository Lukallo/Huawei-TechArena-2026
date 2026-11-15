# PREREG A-r2 (written before the confirm run, after select_grid.csv)
Variant family: missdecay (m,d) applied only to low-propensity known users; everyone else keeps r3 (m=.1,d=.1).
Tried: 32 variants (2 groupings {rate40 = history click rate < 40th pct of known rows (0.294), p40 = r1->r2 click model p < 0.552} x m{0,.05,.2,.4} x d{0,.05,.2,.4}).
Selected on cell 'select' (user half 0 AND days 0-1) by official-scale diff: p40, m=0.05, d=0.2 (+0.040, SE 0.052; realised +0.078, SE 0.106).
Already FAILS the probe bar on select (+0.2 at 2 SE). Confirm is run only to document the null.
Confirm cell: user half 1 AND days 2-4. PASS would need, with a 32-variant discount: official >= +0.3 at >= 3 SE on confirm,
positive on h0,h1,d01,d24, realised not below -1 SE, shuffled-user control within 1 SE of 0. Anything else = FAIL.
