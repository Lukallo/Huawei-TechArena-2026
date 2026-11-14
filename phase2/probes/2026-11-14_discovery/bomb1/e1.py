import pandas as pd, numpy as np, json
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
rows=[json.loads(l) for l in open(D+'feedback.jsonl')]
print(rows[0].keys())
cat=pd.read_csv(D+'catalog.csv'); xp=pd.read_csv(D+'x_pred.csv')
ev=pd.DataFrame(rows)
ev['n']=ev.displayed_items.str.len()
ev['clk']=ev.clicked_item.notna()
print(ev.n.value_counts(), ev.clk.mean())
print(pd.to_datetime(ev.timestamp,unit='s').describe())
# position
e3=ev[(ev.n==3)&ev.clk].copy()
e3['pos']=[d.index(c) for d,c in zip(e3.displayed_items,e3.clicked_item)]
print('pos of click',e3.pos.value_counts(normalize=True).sort_index().values, len(e3))
# click rate by n
print(ev.groupby('n').clk.mean())
# hour of day
ev['hr']=(ev.timestamp%86400)//3600; ev['day']=(ev.timestamp-ev.timestamp.min())//86400
print(ev.groupby('hr').clk.agg(['mean','size']).T.round(3).to_string())
print(ev.groupby('day').clk.agg(['mean','size']))
# user propensity
u=ev.groupby('user_id').clk.sum(); print('user clicks dist',u.value_counts().sort_index().to_dict())
from scipy.stats import binom
print('binom expected', {k:round(5000*binom.pmf(k,20,ev.clk.mean())) for k in range(0,14)})
# user event order: click rate by rank
ev=ev.sort_values('timestamp'); ev['rk']=ev.groupby('user_id').cumcount()
print(ev.groupby('rk').clk.mean().round(3).values)
ev['gap']=ev.groupby('user_id').timestamp.diff()
print(ev.gap.describe())
# items
L=pd.read_parquet(D+'feedback_long.parquet')
it=L.groupby('itemID').clicked.agg(['sum','size']); print(it['size'].describe(), (it['size']).quantile([.5,.9,.99]).values)
print('in catalog', it.index.isin(cat.itemID).mean(), 'imp-weighted', L.itemID.isin(cat.itemID).mean())
cat['len']=(cat.valid_to-cat.valid_from)/3600
print(cat.len.describe()); print((cat.valid_from==cat.valid_from.min()).mean(), (cat.valid_to==cat.valid_to.max()).mean())
print(cat.len.round().value_counts().head(15))
# item first/last seen in feedback
fl=L.groupby('itemID').timestamp.agg(['min','max','size']); fl['span']=(fl['max']-fl['min'])/3600
print(fl.span.describe())
print(((fl['min']-L.timestamp.min())/3600).describe())
# same item twice in slate? items per user repeated?
print('dup in slate', (ev.displayed_items.apply(lambda d: len(set(d))!=len(d))).mean())
ui=L.groupby(['user_id','itemID']).size(); print('user-item repeat impressions', (ui>1).mean(), ui.max())
# x_pred
print(xp.groupby('user_id').size().describe()); print(pd.to_datetime(xp.timestamp,unit='s').describe())
