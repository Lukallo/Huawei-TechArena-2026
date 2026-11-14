import pandas as pd, numpy as np, pickle
O='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_opus'
d=pickle.load(open(f'{O}/data.pkl','rb')); m,fb,cat=d['m'],d['fb'],d['cat']
dupkey=m[m.duplicated(['rowid'],keep=False)].rowid.unique(); print('dropping rowids',len(dupkey))
m=m[~m.rowid.isin(dupkey)].copy()
fb['ts']=((fb.timestamp-pd.Timestamp(0)).dt.total_seconds().astype('int64')) if np.issubdtype(fb.timestamp.dtype,np.datetime64) else fb.timestamp
print('fb ts',fb.ts.min(),fb.ts.max(),'x ts',m.timestamp.min())
vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
seen=set(fb.user_id)
c=fb[fb.clicked_item.notna()][['user_id','clicked_item','ts']]
# per user: dict item->(count,last ts)
g=c.groupby(['user_id','clicked_item']).ts.agg(['count','max']).reset_index()
hist={}
for u,i,n,l in g.itertuples(index=False): hist.setdefault(u,[]).append((i,n,l))
seg=[];mode2=[];ourpast=[]
for u,t,o in zip(m.user_id,m.timestamp,m.ours):
    h=hist.get(u,[])
    val=[(n,l,i) for i,n,l in h if i in vf and vf[i]<=t<vt[i]]
    if u not in seen: s='cold'
    elif not val: s='seen_novalid'
    else: s='warm'
    seg.append(s); mode2.append(max(val)[2] if val else None)
    ourpast.append(any(i==o for i,_,_ in h))
m['seg']=seg; m['mode2']=mode2; m['ourpast']=ourpast
m['day']=(m.timestamp-1736812800)//86400+1
m['hasclk']=m.clicked.notna()
m['onslate']=[o in s for o,s in zip(m.ours,m.slate)]
m['win']=m.ours==m.clicked
print(m.seg.value_counts().to_dict()); print('day counts',m.day.value_counts().sort_index().to_dict())
m.to_pickle(f'{O}/m.pkl')
