"""Issue #90 A4: share of venue-v2 (lane A) offers on round-1 x_pred that are an own past click / past skip.
  python phase2/reoffer/a4_laneA_share.py OFFERS_CSV [DATA_DIR]
OFFERS_CSV = rowid,itemID from solution.predict on the round folder (model built by build_zip.sh on all feedback)."""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
D = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, '..', '..', 'data', 'round-1', 'phase-2-round-1-input')
o = pd.read_csv(sys.argv[1], dtype=str)
f = pd.read_parquet(os.path.join(D, 'feedback_long.parquet')); x = pd.read_parquet(os.path.join(D, 'x_pred.parquet'))
c = pd.read_parquet(os.path.join(D, 'catalog.parquet'))
x = x.merge(o, on='rowid', how='left')
ck = f[f.clicked == 1][['user_id', 'itemID']].drop_duplicates().assign(own_click=1)
sh = f.groupby(['user_id', 'itemID']).clicked.max().reset_index()
sh = sh[sh.clicked == 0][['user_id', 'itemID']].assign(own_skip=1)
x = x.merge(ck, on=['user_id', 'itemID'], how='left').merge(sh, on=['user_id', 'itemID'], how='left').fillna({'own_click': 0, 'own_skip': 0})
warm = x.user_id.isin(set(f.user_id))
m = ck.merge(x[['rowid', 'user_id', 'timestamp']], on='user_id').merge(c, on='itemID')
m = m[(m.valid_from <= m.timestamp) & (m.timestamp < m.valid_to)]
cov = set(m.rowid)
x['has_valid_click'] = x.rowid.isin(cov)
print(f'x_pred rows {len(x)}, warm {warm.mean():.3f}')
print(f'lane A offers that are an own past click: {x.own_click.mean():.4f} of all rows ({int(x.own_click.sum())}); '
      f'{x.own_click[warm].mean():.4f} of warm rows; {x.own_click[x.has_valid_click].mean():.4f} of rows with a valid past click')
print(f'lane A offers that are an own past skip (shown, never clicked): {x.own_skip.mean():.4f} ({int(x.own_skip.sum())})')
print(f'x_pred rows with >=1 own past click valid at row time: {x.has_valid_click.mean():.4f} ({int(x.has_valid_click.sum())});'
      f' mean # valid past clicks among them {m.groupby("rowid").size().mean():.2f}')
