# a7: where the MD-vs-shipped gain sits (by user game history), and cold-item variants on cold rows. Blind r2.
import pandas as pd, numpy as np, sys
sys.argv=['a4','none']
from a4 import *
c=pd.read_parquet('c4_blind.parquet'); V=rules(c)
def pol(sc): return c.assign(sc=sc).sort_values('sc').drop_duplicates('event_id',keep='last').set_index('event_id')
md=pol(V['MD m.1 d.1 (team)']); b=pol(V['L1B shipped r3c (burnt skip)']).loc[md.index]
ug=c.groupby('user_id').gc.max(); g=md.user_id.map(ug).fillna(0); w=md.clicked_any>0
grp=np.where(~w,'cold',np.where(g==0,'warm, no game click',np.where(g<=2,'warm, max gc 1-2','warm, max gc 3+')))
dl=md.won.values-b.won.values; dm=md.val.values-b.val.values; u=md.user_id.values
for k in pd.unique(grp):
    m=grp==k; bo=m&(md.itemID.values!=b.itemID.values)&md.on.values&b.on.values
    print(f"{k:22s} n {m.sum():6d} share {m.mean():.3f} | shipped LB {b.won.values[m].mean():.3f} MD LB {md.won.values[m].mean():.3f} dLB {dl[m].mean():+.4f} +- {boot(dl[m],u[m]):.4f} | dMV {dm[m].mean():+.4f} +- {boot(dm[m],u[m]):.4f} | both-on n {bo.sum()} h2h {dl[bo].mean() if bo.sum() else 0:+.3f} +- {boot(dl[bo],u[bo]) if bo.sum()>50 else float('nan'):.3f}")
# cold variants
hist=fb; gh=hist[(hist.timestamp>=G0)&(hist.clicked==1)]; ah=hist[hist.clicked==1]
tops={'logging-only top':hist[(hist.timestamp<G0)&(hist.clicked==1)].itemID.value_counts(),'all-feedback top':ah.itemID.value_counts(),'game-window top':gh.itemID.value_counts(),
      'game last-2d top':gh[gh.timestamp>=hist.timestamp.max()-2*86400].itemID.value_counts(),'game last-1d top':gh[gh.timestamp>=hist.timestamp.max()-86400].itemID.value_counts()}
Lt=L[L.timestamp>=T2]; Lt=Lt[Lt.groupby('event_id').clicked.transform('sum')>0]
coldev=md.index[~w.values]; Lc=Lt[Lt.event_id.isin(coldev)]; evt=Lc.drop_duplicates('event_id').set_index('event_id')
cv=cat.set_index('itemID'); key=Lc.set_index(['event_id','itemID']).clicked
print('cold clicked slates',len(evt), 'avg slate size',len(Lc)/len(evt))
base=None
for k,vc in tops.items():
    items=[i for i in vc.index[:30] if i in cv.index]
    pick=pd.Series(index=evt.index,dtype=object)
    for i in items[::-1]:
        ok=(cv.valid_from[i]<=evt.timestamp)&(evt.timestamp<cv.valid_to[i]); pick[ok]=i
    wv=key.reindex(pd.MultiIndex.from_arrays([evt.index,pick.values])).values; on=~np.isnan(wv); lb=np.nan_to_num(wv)
    if base is None: base=lb
    d=lb-base
    print(f"{k:18s} top item {items[0][-6:]} distinct picks {pick.nunique()} on-rate {on.mean():.3f} win|on {lb[on].mean():.3f} LB {lb.mean():.3f} +- {boot(lb,evt.user_id.values):.3f} | d vs logging-top {d.mean():+.3f} +- {boot(d,evt.user_id.values):.3f}")
# what do cold users choose: share of cold clicks by item rank in game-window popularity
r=gh.itemID.value_counts(); rk=Lc[Lc.clicked==1].itemID.map(pd.Series(np.arange(len(r)),index=r.index)).fillna(999)
print('cold winners by game-pop rank:',(rk.clip(upper=10).value_counts(normalize=True).sort_index().round(3)).to_dict())
on1=Lc.groupby('event_id').itemID.apply(lambda s:(s==r.index[0]).any()); print('game-top item on cold slates',on1.mean().round(3),' its win when on',Lc[(Lc.itemID==r.index[0])].clicked.mean().round(3))
