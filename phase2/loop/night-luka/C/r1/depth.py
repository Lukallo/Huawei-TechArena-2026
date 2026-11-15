"""History depth per round: share of x_pred users with >=2 distinct clicked items in the round's feedback."""
import pandas as pd
for r in (1, 2):
    inp = f"C:/Users/luka/Documents/Huawei/phase-2-round-{r}-input"
    fb = pd.read_csv(f"{inp}/feedback_long.csv"); x = pd.read_csv(f"{inp}/x_pred.csv")
    us = set(x.user_id); f = fb[fb.user_id.isin(us)]
    k = f[f.clicked == 1].groupby("user_id").itemID.nunique()
    ev = f.groupby("user_id").size()
    print(f"round {r}: x_pred users {len(us)}, with any event {len(ev)}, clicks>=1 {len(k)}, >=2 distinct clicked items {(k>=2).sum()}, >=3 {(k>=3).sum()}, median events/user {ev.median()}")
