import pandas as pd, numpy as np, glob, sys
sys.argv=['a4','none']
from a4 import *
c=pd.read_parquet('c4_blind.parquet'); V=rules(c)
def pol(sc): return c.assign(sc=sc).sort_values('sc').drop_duplicates('event_id',keep='last').set_index('event_id')[['itemID','on','won','user_id','clicked_any','timestamp']]
l1=pol(V['L1 most recent']); md=pol(V['MD m.1 d.1 (team)']).loc[l1.index]
x=pd.read_parquet(I+'x_pred.parquet'); Lt=L[L.timestamp>=T2]
ev=Lt.drop_duplicates('event_id')[['event_id','user_id','timestamp']].merge(x,on=['user_id','timestamp'],how='left')
print('events matched to rowid',ev.rowid.notna().mean(), 'dups',ev.event_id.duplicated().sum())
ev=ev.drop_duplicates('event_id').set_index('event_id')
key=Lt.set_index(['event_id','itemID']).clicked
for fpath in sorted(glob.glob(R+'r2_ours_*.csv')):
    s=pd.read_csv(fpath,dtype=str).set_index('rowid').itemID
    p=ev.rowid.map(s).loc[l1.index]
    mi=pd.MultiIndex.from_arrays([l1.index,p.values]); w=key.reindex(mi).values
    print(fpath.split('model_')[-1],'on-rate %.3f win|on %.3f LB %.4f | =L1 %.3f =MD %.3f | warm: =L1 %.3f =MD %.3f'%((~np.isnan(w)).mean(),np.nanmean(w),np.nan_to_num(w).mean(),(p.values==l1.itemID.values).mean(),(p.values==md.itemID.values).mean(),
      (p.values==l1.itemID.values)[l1.clicked_any.values>0].mean(),(p.values==md.itemID.values)[l1.clicked_any.values>0].mean()))
# by day and by warm/cold: L1 vs MD
for nm,p in (('L1',l1),('MD',md)):
    day=((p.timestamp-T2)//86400).astype(int)
    print(nm,'LB by day',p.groupby(day).won.mean().round(3).to_dict(),'on by day',p.groupby(day).on.mean().round(3).to_dict(),'warm LB',p.won[p.clicked_any>0].mean().round(4),'cold LB',p.won[p.clicked_any==0].mean().round(4))
