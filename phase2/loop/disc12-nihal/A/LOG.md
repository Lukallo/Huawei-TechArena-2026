# A / LISTENER log
Bar written 12:08 UTC BEFORE confirming tests: bomb = +0.03 slate_acc (or +1.0 share pt) z>=3 both halves + shuffled ctrl ~0; lever = +0.005 slate_acc (or +0.3 pt) z>=2 both halves.
Test: clicked test-day slates; score ranks 3 items; slate_acc = P(top-scored item is the clicked one), ties split. Fit strictly before test day. Splits: fit d0-1/test d2; fit d0/test d1.
Baseline score (shipped rule analogue): past click (most recent first) > item train click count.
H1 cooc: fresh items re-ranked by appeal * cooc-lift with user's past clicks.
H2 appeal-weighted warm choice; H3 click-strength (uidx at click); H4 position; H5 item age/validity.
Results (12:15 UTC): no PASS. Scripts feat.py e1..e8.py, lg.py. See handback report.
- position: none. cooc: +0.006/+0.001 slate_acc over lift (below bar). warm alt pick: +1.08+-0.92 / +0.14+-1.20 (noise).
- lift vs raw clicks ranking: +0.0186 (z5.4) / +0.0102 (z3.2) slate_acc but already r4fast default and top-1 item identical.
- mechanism: MNL with outside option growing in user event index; past-click multiplier 12x (0-6h) -> 3x (60-72h); burnt 1.45x.
