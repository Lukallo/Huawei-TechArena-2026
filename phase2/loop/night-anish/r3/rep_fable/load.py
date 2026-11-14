import pandas as pd, numpy as np, json
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
xp=pd.read_csv(f'{D}/r2in/x_pred.csv'); cat=pd.read_csv(f'{D}/r2in/catalog.csv')
fb=pd.read_json(f'{D}/r2in/feedback.jsonl',lines=True)
lab=pd.read_csv(f'{D}/r2lab/phase-2-round-2-labels.csv.gz')
ours=pd.read_csv(f'{D}/r2_ours_submitted_model_r2riv.csv')
t0=xp.timestamp.min()
print('xp',xp.shape,xp.timestamp.min(),xp.timestamp.max(),'dup(user,ts)',xp.duplicated(['user_id','timestamp']).sum(),'users',xp.user_id.nunique())
print('fb',fb.shape,fb.timestamp.min(),fb.timestamp.max(),'click rate',fb.clicked_item.notna().mean(), 'slate len',fb.displayed_items.str.len().describe().round(2).to_dict())
print('lab',lab.shape,lab.timestamp.min(),lab.timestamp.max())
l2=lab[lab.timestamp>=t0]
print('l2 events',l2.event_id.nunique(),'rows',len(l2),'clicks',l2.clicked.sum(), 'dup ev key', l2.drop_duplicates('event_id').duplicated(['user_id','timestamp']).sum())
ev=l2.groupby('event_id').agg(user_id=('user_id','first'),timestamp=('timestamp','first'),n=('itemID','size'),nclk=('clicked','sum')).reset_index()
print(ev.n.describe().round(2).to_dict(), ev.nclk.value_counts().to_dict())
m=xp.merge(ev,on=['user_id','timestamp'],how='left'); print('xp matched',m.event_id.notna().mean(), len(m))
print('cat',cat.shape, cat.valid_from.describe().to_dict(), cat.valid_to.describe().to_dict())
print('ours items',ours.itemID.nunique(), ours.itemID.value_counts().head(5).values)
# events in fb in r1 window?
print(pd.cut(fb.timestamp,[0,1736380800-1,1736812800-1,2e9]).value_counts().to_dict())
print(json.load(open(f'{D}/r1in/round_config.json'))['window'])
