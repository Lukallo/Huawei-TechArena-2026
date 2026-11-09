# R13 item-to-item transitions on real data (magpie, 3 Nov ~09:30 UTC)

`tools/loop/mg_r13_pretest.py` (patch `work_c5/r13_block.txt` on the mg_c8 harness), BASE=combo9, clicks < C4 only.
Pairs from each user's time-ordered deduped clicks: directed next-click transitions (743k cells) and co-clicks within
1 h among the next 3 clicks (168k cells). Shrunk lift log[(n_ij + 5 p_j) / (n_i + 5) / p_j] of the candidate given the
event's last 1 / last 3 clicked items (98.9 % of val events have one).

Standalone within-slate AUC: transition last-1 0.5026, last-3 max 0.5207; 1 h co-click last-1 0.5040, last-3 max 0.5056
(taste cosine ft_cos 0.7927). corr(co-click, taste) 0.035. Residual over combo9: all 8 cols R250 -0.00006 (0/4),
R500 -0.00012; transitions only -0.00005 / -0.00008; co-click only -0.00003 / -0.00007. DEAD.

Reading: the real choice process has no item-to-item sequence signal beyond mean taste. That matches R6, where the
recency-weighted centroid and the max-over-history forms lost. Mechanism (b) from R12 is ruled out. (a), structure
beyond 8-D, has its cheap forms dead already: item-kNN co-occurrence, SGNS (J40g), EASE (J40d cols), Mult-VAE (J42),
graph (J41), WALS/BPMF 16 (J40e), 16-D items (R8). All are either absorbed or too weak at ~15 clicks per item.
