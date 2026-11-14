from lib import *
for Td in [2.0,3.0,4.0]:
    d=load(Td); n=d.rowid.nunique()
    p=pick(d,d.base)
    g=d.groupby('rowid')
    anywin=g.won.max()            # a past click won
    anyon=g.on_slate.max()
    print(f'== T={Td} warm clicked rows {n}; cands/row {len(d)/n:.2f}; cands on slate/row {d.on_slate.sum()/n:.2f}')
    print(f' winner is a valid past click: {anywin.mean()*100:.1f}%  (= perfect chooser among past clicks, LB and exact since winner is on slate)')
    print(f' shipped: LB {p.won.mean()*100:.1f}, on-slate {p.on_slate.mean()*100:.1f}, os_score {p.won.sum()/p.on_slate.sum()*100:.1f}')
    print(f' top-1 accuracy of shipped given winner is a past click: {p.won[anywin[p.index].values].mean()*100:.1f}%')
    # rank of the winner under shipped ordering
    d['rk']=g.base.rank(ascending=False,method='first')
    w=d[d.won]; print(' rank of winner under shipped order:',(w.rk.clip(upper=5).value_counts(normalize=True).sort_index()*100).round(1).to_dict())
    print(' top-2 / top-3 coverage (of all warm rows):',round((w.rk<=2).sum()/n*100,1),round((w.rk<=3).sum()/n*100,1))
    # when shipped pick loses but is on slate: who wins?
    lose=p[(~p.won)]; lw=anywin[lose.index]
    print(f' shipped loses on {len(lose)/n*100:.1f}% rows: pick off-slate {(~lose.on_slate).mean()*100:.1f}% of those; other past click won {lw.mean()*100:.1f}%; non-past-click won {(1-lw.mean())*100:.1f}%')
    # by number of candidates
    nc=g.size().clip(upper=8); x=pd.DataFrame({'nc':nc,'ceil':anywin,'ship':p.won.reindex(nc.index)})
    print(x.groupby('nc').agg(n=('ceil','size'),ceil=('ceil','mean'),ship=('ship','mean')).round(3).T.to_string())
    # margin: top count minus second count
    s=d.sort_values(['rowid','rk']); top=s[s.rk==1].set_index('rowid').nclk; sec=s[s.rk==2].set_index('rowid').nclk.reindex(top.index).fillna(0)
    x=pd.DataFrame({'margin':(top-sec).clip(upper=4),'ceil':anywin.reindex(top.index),'ship':p.won.reindex(top.index),'on':p.on_slate.reindex(top.index)})
    print(' by margin (top count - 2nd count):'); print(x.groupby('margin').agg(n=('ceil','size'),ceil=('ceil','mean'),ship=('ship','mean'),on=('on','mean')).round(3).T.to_string())
