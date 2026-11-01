# Box results

Newest candidate CSV lines go at the top: `CANDIDATE <file>: <families kept>, held-out <delta> (<k>/4), val <auc>`.
Below them, one section per idea: claim time, what ran (driver, log), standalone AUC, within-event Spearman,
the gate verdict, and KEPT/DEAD.

Baseline: r6_rg pool (board 0.830878), full-val 0.81747. Folds [0.81402, 0.81916, 0.82030, 0.81644].
Already dead before the box: `stack_rg.py` (−0.00074), `rgblend.py cv` reweighting (−0.00005), our pre-exposure
sf/lw/old families (all negative), ATU audience views (`audience_exp.py`, −0.00003).
