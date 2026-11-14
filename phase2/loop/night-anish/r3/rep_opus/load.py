import pandas as pd, numpy as np, json, pickle
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
O='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_opus'
x=pd.read_csv(f'{D}/r2in/x_pred.csv'); ours=pd.read_csv(f'{D}/r2_ours_submitted_model_r2riv.csv')
x=x.merge(ours.rename(columns={'itemID':'ours'}),on='rowid',how='left')
print('rows',len(x),'ours missing',x.ours.isna().sum(),'dup (u,t)',x.duplicated(['user_id','timestamp']).sum())
cat=pd.read_csv(f'{D}/r2in/catalog.csv')
fb=pd.read_json(f'{D}/r2in/feedback.jsonl',lines=True)
print('fb',len(fb),'fb ts range',fb.timestamp.min(),fb.timestamp.max())
lab=pd.read_csv(f'{D}/r2lab/phase-2-round-2-labels.csv.gz')
t0=x.timestamp.min(); lab=lab[lab.timestamp>=t0]
print('label rows in window',len(lab),'events',lab.event_id.nunique())
ev=lab.groupby('event_id').agg(user_id=('user_id','first'),timestamp=('timestamp','first'),slate=('itemID',lambda s:frozenset(s)),nclk=('clicked','sum'))
clk=lab[lab.clicked==1].groupby('event_id').itemID.first()
ev['clicked']=clk; print('events with >1 click',(ev.nclk>1).sum())
ev=ev.reset_index()
m=x.merge(ev,on=['user_id','timestamp'],how='left')
print('x rows matched',m.event_id.notna().sum(),'dup matches',len(m)-len(x))
pickle.dump(dict(m=m,fb=fb,cat=cat),open(f'{O}/data.pkl','wb'))
