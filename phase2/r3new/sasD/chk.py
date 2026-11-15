import pickle,time,bisect,numpy as np,pandas as pd
d='C:/Users/luka/Documents/Huawei/phase-2-round-3-input/'
out=pickle.load(open('fast_out.pkl','rb')); xp=pd.read_csv(d+'x_pred.csv',dtype={'rowid':str}); cat=pd.read_csv(d+'catalog.csv')
o=pd.DataFrame(out,columns=['rowid','itemID'])
print(len(o),o.rowid.is_unique,set(o.rowid)==set(xp.rowid))
m=xp.merge(o,on='rowid').merge(cat,on='itemID',how='left')
print('in catalog',m.valid_from.notna().all(),'valid',((m.valid_from<=m.timestamp)&(m.timestamp<m.valid_to)).all())
fl=pd.read_parquet(d+'feedback_long.parquet'); warm=set(fl[fl.clicked==1].user_id)
cold=~m.user_id.isin(warm); print('cold rows',cold.sum(), m[cold].itemID.value_counts().head(3).tolist())
# orig phase timing sample: groupby loop on 100k events + seq_for
t=time.time(); ev=fl.iloc[:300000]; r=[(g.user_id.iloc[0],int(g.timestamp.iloc[0]),list(g.itemID),g.clicked.to_numpy()) for _,g in ev.groupby('event_id',sort=False)]
print('orig groupby loop 100k events s',time.time()-t)
# seq equivalence
clk=fl[fl.clicked==1].sort_values(['user_id','timestamp']); utss={u:g.timestamp.to_numpy() for u,g in clk.groupby('user_id',sort=False)}
print('ok')
