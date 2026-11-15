"""usage: cold_of.py INPUT_DIR picks.csv [...]  -> top items each policy offers on cold rows (no valid feedback click)."""
import sys, pandas as pd
d = sys.argv[1]
fb = pd.read_parquet(d + '/feedback_long.parquet'); x = pd.read_parquet(d + '/x_pred.parquet'); cat = pd.read_csv(d + '/catalog.csv')
c = fb[fb.clicked == 1][['user_id', 'itemID']].drop_duplicates().merge(cat, on='itemID').merge(x, on='user_id')
warm = set(c[(c.valid_from <= c.timestamp) & (c.timestamp < c.valid_to)].rowid.astype(str))
x['rowid'] = x.rowid.astype(str); cold = x[~x.rowid.isin(warm)]
print(f'cold rows {len(cold)} ({len(cold) / len(x):.3f}), cold users {cold.user_id.nunique()}')
for p in sys.argv[2:]:
    s = pd.read_csv(p, dtype=str).set_index('rowid').itemID.reindex(cold.rowid).value_counts(normalize=True).head(3)
    print(f'  {p}: ' + ', '.join(f'{i[:14]} {v:.3f}' for i, v in s.items()))
