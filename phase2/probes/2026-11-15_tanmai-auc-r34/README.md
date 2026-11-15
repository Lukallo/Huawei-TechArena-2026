# Within-slate AUC and slate_acc on pooled game slates, rounds 3 and 4 only (Tanmai, 15 Nov ~15:00 UTC)

No round-1/2 data. `auc_r34.py` (docstring has the design). Round 4: train on the round-4 feedback days 0-5, test on game days 6-7 (44,804 slates). Round 3: round-3 input -> the round-3 GAME labels (104,163 slates). Outputs: `auc_r4_out.txt`, `auc_r3_out.txt`. Laptop, 3.9 GB RAM, ~1 min each.
