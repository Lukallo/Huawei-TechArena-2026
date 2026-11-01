# loop-magpie results

Banners (board scores, CANDIDATE CSV, CANDIDATE BOMB) go at the top, newest first. Then one section per tested idea,
newest last: id, script, standalone VAL_DAY=4 AUC, within-event Spearman vs the r6_rg blend, held-out delta + folds
from `tools/loop/mg_gate.py`, leak argument, verdict.

Reference: r6_rg pool full-val 0.81747 (board 0.830878); rglgb standalone 0.81152, Spearman vs our pool 0.906.
