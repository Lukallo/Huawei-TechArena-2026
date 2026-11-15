import pandas as pd, numpy as np
f=pd.read_parquet('C:/ta/data/r2in/feedback_long.parquet'); print(f.dtypes.to_dict()); print(len(f))
c=pd.read_csv('C:/ta/data/r2in/catalog.csv'); print(c.dtypes.to_dict(), len(c))
x=pd.read_parquet('C:/ta/data/r2in/x_pred.parquet'); print(x.dtypes.to_dict())
lab=pd.read_csv('C:/ta/data/labels/r2_labels.csv'); print(lab.dtypes.to_dict())
for name,d in [('hist',f),('lab',lab)]:
    d=d.copy(); d['pos']=d.groupby('event_id').cumcount(); d['n']=d.groupby('event_id').itemID.transform('size')
    d['anyc']=d.groupby('event_id').clicked.transform('max')
    k=d[(d.anyc==1)]
    print(name,'click share by pos, per slate size'); print(k.pivot_table(index='n',columns='pos',values='clicked',aggfunc='mean').round(3).iloc[:6,:6])
    # is order sorted by itemID?
    srt=d.groupby('event_id').itemID.apply(lambda s:list(s)==sorted(s)).mean(); print('sorted by itemID share',srt)
    print('click rate overall events', d.groupby('event_id').clicked.max().mean())
t=f.groupby('event_id').timestamp.first(); print('hist per day events', ((t-t.min())//86400).value_counts().sort_index().to_dict())
e=f.groupby('event_id').agg(t=('timestamp','first'),n=('itemID','size'),c=('clicked','max')); e['d']=(e.t-e.t.min())//86400
print(e.groupby('d').agg(n=('n','mean'),c=('c','mean')).round(3))
