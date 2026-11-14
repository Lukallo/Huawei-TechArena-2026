import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
for r in (1,2):
    E=pd.read_parquet(f'ent{r}.parquet')
    E['crank']=E.crank.fillna(0).astype(int); E['rrank']=E.rrank.fillna(0).astype(int)
    def cls(a):
        if a.crank==1: return 'P1'
        if a.crank>1 and a.rrank==1: return 'PR'
        if a.crank==2: return 'P2'
        if a.crank>2: return 'P3+'
        if a.shown>0: return 'SH'
        return 'NS'
    E['cls']=np.select([E.crank==1,(E.crank>1)&(E.rrank==1),E.crank==2,E.crank>2,E.shown>0],['P1','PR','P2','P3+','SH'],'NS')
    nrow=E.row.nunique()
    print(f'=== round {r}: rows {nrow}, entries {len(E)}, mean ns {len(E)/nrow:.2f}')
    print('ns dist',E.drop_duplicates('row').ns.value_counts(normalize=True).sort_index().round(3).to_dict())
    g=E.groupby('cls').agg(n=('win','size'),rows=('row','nunique'),ours=('ours','mean'))
    g['share_ent']=g.n/len(E); g['slate_presence']=g.rows/nrow
    C=E[E.clk]; gc=C.groupby('cls').agg(nc=('win','size'),winrate=('win','mean'),wins=('win','sum')); gc['winshare']=gc.wins/C.win.sum()
    print(g.join(gc).round(3))
    # by user type: new / known no valid past / warm
    ut=E.drop_duplicates('row').assign(ut=lambda x: np.where(x.known==0,'new',np.where(x.npc==0,'cold','warm')))
    print(ut.groupby('ut').agg(rows=('row','size'),ns=('ns','mean'),clk=('clk','mean')).round(3))
    E['ut']=np.where(E.known==0,'new',np.where(E.npc==0,'cold','warm'))
    print(pd.crosstab(E.ut,E.cls).div(E.drop_duplicates('row').groupby('ut').size(),axis=0).round(3))
    # non-past items: concentration
    N=E[E.cls.isin(['NS','SH'])]
    vc=N.item.value_counts()
    print('non-past distinct items',len(vc),'top10 share of entries',(vc.head(10).sum()/len(N)).round(3),'top 30',(vc.head(30).sum()/len(N)).round(3))
    N=N.assign(day=(N.t-N.t.min())//86400)
    for d,x in N.groupby('day'):
        v=x.item.value_counts(); nr=E[(E.t-E.t.min())//86400==d].row.nunique()
        print(' day',d,'rows',nr,'top items presence:',(v.head(8)/nr).round(3).tolist(),'distinct',len(v))
    E.to_parquet(f'entc{r}.parquet')
