# a1: what predicts the winner on a pooled game slate, by the item's relation to the user's history.
import pandas as pd, numpy as np, sys
R='C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/shared/venue_data/round-2/'
I=R+'phase-2-round-2-input/'
fb=pd.read_parquet(I+'feedback_long.parquet'); L=pd.read_parquet('labels2.parquet')
G0=1736380800; T2=1736812800
def run(hist,test,tag):
    print('\n=====',tag,'hist ev',hist.event_id.nunique(),'test ev',test.event_id.nunique())
    test=test.copy(); ec=test.groupby('event_id').clicked.transform('sum'); test['n']=test.groupby('event_id').itemID.transform('size')
    print('test click rate',(test.drop_duplicates('event_id').assign(c=ec.loc[test.drop_duplicates('event_id').index]).c.mean()))
    test=test[ec>0]
    hist=hist.copy(); hist['g']=hist.timestamp>=G0
    f=hist.groupby(['user_id','itemID']).agg(shows=('clicked','size'),clk=('clicked','sum'),gshow=('g','sum'),
        gclk=('clicked',lambda s:0)).reset_index()
    hc=hist[hist.clicked==1]
    f2=hc.groupby(['user_id','itemID']).agg(lastc=('timestamp','max'),gclk2=('g','sum')).reset_index()
    f=f.merge(f2,how='left',on=['user_id','itemID']); f['gclk']=f.gclk2.fillna(0)
    f['rrank']=f.groupby('user_id').lastc.rank(ascending=False,method='first')
    # last game click
    gl=hc[hc.g].sort_values('timestamp').groupby('user_id').itemID.last().rename('lastg')
    f['lastg']=f.user_id.map(gl); f['is_lastg']=f.itemID==f.lastg
    pop=hist[hist.g].itemID.value_counts(normalize=False); npg=hist[hist.g].event_id.nunique()
    d=test.merge(f,how='left',on=['user_id','itemID'])
    d['gpop']=d.itemID.map(pop).fillna(0)/max(npg,1)
    d['warm']=d.user_id.isin(set(hist.user_id))
    def cat(r): return 0
    c=np.where(~d.warm,'9 colduser',
      np.where(d.shows.isna(),'8 never shown',
      np.where(d.clk.fillna(0)==0, np.where(d.gshow>0,'7 shown game, never clk','6 shown log only, never clk'),
      np.where(d.rrank==1, np.where(d.is_lastg,'1 most recent clk (game)','2 most recent clk (log)'),
      np.where(d.gclk>0,'3 older clk, game','4 older clk, log')))))
    d['cat']=c
    t=d.groupby('cat').agg(rows=('clicked','size'),win=('clicked','mean'),n=('n','mean'),slates=('event_id','nunique'))
    t['slate_cov']=t.slates/d.event_id.nunique(); print(t.round(4))
    # recency rank
    print('by recency rank of past click:'); print(d[d.clk>0].groupby(d.rrank.clip(upper=6)).clicked.agg(['size','mean']).round(4))
    # game clicks count
    print('by # game clicks on item:'); print(d[d.warm].groupby(d.gclk.fillna(0).clip(upper=5)).clicked.agg(['size','mean']).round(4))
    # game shown-not-clicked count for never-clicked
    nv=d[d.warm&(d.clk.fillna(0)==0)]
    print('never clicked, by # shows:'); print(nv.groupby(nv.shows.fillna(0).clip(upper=6)).clicked.agg(['size','mean']).round(4))
    # popularity of item on game slates (team-count proxy) among never-shown
    ns=d[d.shows.isna()|~d.warm]
    print('never shown, by game-slate prevalence decile:'); print(ns.groupby(pd.cut(ns.gpop,[-1,0,.001,.003,.01,.03,.1,1])).clicked.agg(['size','mean']).round(4))
    print('by slate size, win of cat1/2:'); print(d[d.rrank==1].groupby('n').clicked.agg(['size','mean']).round(3).T)
    # hours since last click for most recent
    m=d[d.rrank==1]; h=(m.timestamp-m.lastc)/3600
    print('most recent click win by hours since:'); print(m.groupby(pd.cut(h,[0,6,12,24,48,72,96,120,168,240,400])).clicked.agg(['size','mean']).round(3).T)
    return d
d=run(fb, L[L.timestamp>=T2], 'BLIND r2 input -> r2 game labels')
d.to_parquet('d_blind.parquet')
CUT=G0+3*86400
run(fb[fb.timestamp<CUT], fb[fb.timestamp>=CUT], 'WITHIN input: <12Jan -> game 12-13Jan')
