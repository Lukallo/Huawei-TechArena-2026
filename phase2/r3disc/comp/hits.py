import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
E2=pd.read_parquet('entc2.parquet'); E1=pd.read_parquet('entc1.parquet')
t0=E2.t.min(); E2['day']=(E2.t-t0)//86400
C=E2[E2.clk]
for ut in ['new','cold','warm']:
    X=C[C.ut==ut]; nr=X.row.nunique()
    print(f'== {ut}: clicked rows {nr}; ours win share {X[X.ours==1].win.sum()/nr:.3f}')
    g=X.groupby('item').agg(pres=('row','size'),wins=('win','sum'),ours=('ours','sum'),gclk1=('gclk1','first'),gsh1=('gsh1','first'),cls=('cls','first'))
    g['share_if_always']=g.wins/nr; g['win_when_on']=g.wins/g.pres; g['pres']=g.pres/nr
    if ut!='warm': print(g.sort_values('wins',ascending=False).head(7).round(3).to_string())
    print(' ours by day:',(X[X.ours==1].groupby('day').win.sum()/X.groupby('day').row.nunique()).round(3).tolist())
    if ut=='new':
        for it in g.sort_values('wins',ascending=False).index[:3]:
            print('  ',it[-6:],'win share by day',(X[X.item==it].groupby('day').win.sum()/X.groupby('day').row.nunique()).round(3).tolist())
# round-1 stats for the same items: new-user win rates in round 1 (could we have predicted the best hit?)
C1=E1[E1.clk]
for ut in ['new','warm']:
    X=C1[(C1.ut==ut)]; nr=X.row.nunique()
    g=X.groupby('item').agg(pres=('row','size'),wins=('win','sum')); g['win_when_on']=g.wins/g.pres; g['pres']=g.pres/nr
    g=g[g.pres>0.01].sort_values('win_when_on',ascending=False).head(8)
    print(f'-- round 1 {ut} users: items on >=1% slates, by win rate when on'); print(g.round(3).assign(tail=[i[-6:] for i in g.index]).to_string(index=False))
top=C[C.ut=='new'].groupby('item').win.sum().sort_values(ascending=False).index[:5]; print('r2 new-user top winners tails:',[i[-6:] for i in top])
# warm users: NS/SH hits (never clicked by user) vs P1 when on slate, by hit, r2
W=C[(C.ut=='warm')]; p1=W[W.cls=='P1'].set_index('row').win.rename('p1w'); H=W[W.cls.isin(['NS','SH'])].join(p1,on='row')
g=H.groupby('item').agg(n=('win','size'),win=('win','mean'),p1w=('p1w','mean'),shown=('shown','mean')).sort_values('n',ascending=False).head(8); print(g.round(3).assign(tail=[i[-6:] for i in g.index]).to_string(index=False))
