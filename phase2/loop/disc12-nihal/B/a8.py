# a8: run the REAL r4fast/solution.py (_picks) on the round-2 input with shipped-r3c settings vs WARM_RULE=missdecay, score on r2 labels.
import pandas as pd, numpy as np, sys, importlib.util, json
from a2 import boot
R='C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/shared/venue_data/round-2/'; I=R+'phase-2-round-2-input'
S='C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/shared/phase2/r3new/'
spec=importlib.util.spec_from_file_location('sol',S+'r4fast/solution.py'); sol=importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
cands=json.load(open(S+'r4plan/cands.json'))
cfg={'r3c shipped (defaults)':{}, 'r3c + WARM_RULE=missdecay':{'WARM_RULE':'missdecay'}, 'r3c + missdecay + NU_WINDOW 5d':{'WARM_RULE':'missdecay','NU_WINDOW_DAYS':5.0}}
for k in ('L1','L1B','MD','MDE','MC','MDS','MDW5'): cfg['cand '+k]=cands[k]
L=pd.read_parquet('labels2.parquet'); T2=1736812800; L=L[L.timestamp>=T2]; L=L[L.groupby('event_id').clicked.transform('sum')>0]
x=pd.read_parquet(I+'/x_pred.parquet'); ev=L.drop_duplicates('event_id')[['event_id','user_id','timestamp']].merge(x,on=['user_id','timestamp']).drop_duplicates('event_id')
key=L.set_index(['event_id','itemID']).clicked; u=ev.user_id.values
fb=pd.read_parquet(I+'/feedback_long.parquet'); warm=ev.user_id.isin(set(fb[fb.clicked==1].user_id)).values
h=(pd.util.hash_pandas_object(pd.Series(u),index=False).values%2).astype(bool)
res={}
for k,c in cfg.items():
    s=dict(sol.SETTINGS); s.update(c); p=sol._picks(I,s).set_index('rowid').itemID
    pk=ev.rowid.astype(str).map(p).values; wv=key.reindex(pd.MultiIndex.from_arrays([ev.event_id.values,pk])).values
    res[k]=(pk,~np.isnan(wv),np.nan_to_num(wv))
b=res['r3c shipped (defaults)']
print('clicked slates',len(ev),'warm share',warm.mean().round(3))
print('config | on-rate | win|on | LB +-SE | warm LB | cold LB | dLB vs shipped +-SE (z) [h1,h2] | differ | both-on n: shipped win -> new win, d +-SE')
for k,(pk,on,lb) in res.items():
    d=lb-b[2]; se=boot(d,u) if k!='r3c shipped (defaults)' else 0; df=pk!=b[0]; bo=df&on&b[1]
    print(f"{k:32s} {on.mean():.3f} {lb[on].mean():.3f} {lb.mean():.4f} {boot(lb,u):.4f} | {lb[warm].mean():.4f} | {lb[~warm].mean():.4f} | {d.mean():+.4f} {se:.4f} ({d.mean()/(se+1e-12):+.1f}) [{d[h].mean():+.4f},{d[~h].mean():+.4f}] | {df.mean():.3f} | {bo.sum()}: {b[2][bo].mean() if bo.sum() else 0:.3f} -> {lb[bo].mean() if bo.sum() else 0:.3f}, {d[bo].mean() if bo.sum() else 0:+.3f} {boot(d[bo],u[bo]) if bo.sum()>50 else float('nan'):.3f}")
print('\n-- vs cand MD')
b=res['cand MD']
for k in ('cand MDE','cand MDS','cand MC','cand L1','cand L1B'):
    pk,on,lb=res[k]; d=lb-b[2]; se=boot(d,u); df=pk!=b[0]; bo=df&on&b[1]
    print(f"{k:12s} dLB {d.mean():+.4f} {se:.4f} (z {d.mean()/se:+.1f}) [{d[h].mean():+.4f},{d[~h].mean():+.4f}] differ {df.mean():.3f} both-on {bo.sum()}: MD {b[2][bo].mean():.3f} -> {lb[bo].mean():.3f}, {d[bo].mean():+.3f} +- {boot(d[bo],u[bo]):.3f} | only-MD-on {(df&b[1]&~on).sum()} win {b[2][df&b[1]&~on].mean():.3f} | only-new-on {(df&~b[1]&on).sum()}")
