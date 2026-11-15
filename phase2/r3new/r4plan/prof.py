import sys, pandas as pd, numpy as np, json
d = sys.argv[1]
fb = pd.read_parquet(d + '/feedback_long.parquet')
cfg = json.load(open(d + '/round_config.json')); W0, W1 = cfg['window']
print(d, 'cols', list(fb.columns), 'rows', len(fb))
fb['pfx'] = fb.event_id.str.split('_').str[0]
ev = fb.groupby('event_id').agg(pfx=('pfx', 'first'), u=('user_id', 'first'), t=('timestamp', 'first'), n=('itemID', 'size'), c=('clicked', 'sum'))
print('window', W0, W1, 'fb t range', ev.t.min(), ev.t.max(), 'days before W0: %.2f..%.2f' % ((W0 - ev.t.min()) / 86400, (W0 - ev.t.max()) / 86400))
print(ev.groupby('pfx').agg(events=('n', 'size'), mean_size=('n', 'mean'), ctr=('c', lambda s: (s > 0).mean()), tmin=('t', 'min'), tmax=('t', 'max')))
print('slate size dist by pfx'); print(pd.crosstab(ev.pfx, ev.n.clip(upper=9), normalize='index').round(3))
ev['day'] = (ev.t - ev.t.min()) // 86400
print(pd.crosstab([ev.pfx, ev.day], ev.n.clip(upper=9)))
x = pd.read_parquet(d + '/x_pred.parquet'); print('x_pred', len(x), x.user_id.nunique(), 'x t', x.timestamp.min(), x.timestamp.max())
print('x_pred users in fb', x.user_id.drop_duplicates().isin(ev.u).mean())
