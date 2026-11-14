import pandas as pd, numpy as np, json
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')]).sort_values(['timestamp','event_id']).reset_index(drop=True)
cat=pd.read_csv(D+'catalog.csv'); t0=ev.timestamp.min()
ev['rk']=ev.groupby('user_id').cumcount(); ev['clk']=ev.clicked_item.apply(lambda c:isinstance(c,str))
base=ev.groupby('rk').clk.mean()/3
L=ev.explode('displayed_items').rename(columns={'displayed_items':'itemID'}); L['c']=(L.itemID==L.clicked_item).astype(int); L['e']=L.rk.map(base)
L['first']=L.groupby('itemID').timestamp.transform('min'); L['last']=L.groupby('itemID').timestamp.transform('max'); L['age']=(L.timestamp-L['first'])/3600
it=L.groupby('itemID').agg(c=('c','sum'),e=('e','sum'),n=('c','size'),first=('first','first'),last=('last','first')).reset_index()
it['lift']=it.c/it.e; it=it.merge(cat,on='itemID',how='left')
it['life']=(it['last']-it['first'])/3600; it['rate']=it.n/(it.life+1)
print('exposure rate per hour quantiles',it.rate.quantile([.01,.1,.5,.9,.99]).round(2).values)
print('corr(n, lift) spearman',it[['n','lift','rate','life']].corr('spearman').round(3))
it['nb']=pd.qcut(it.n,8,duplicates='drop'); print(it.groupby('nb').agg(lift=('c','sum'),e=('e','sum'),k=('n','size')).assign(r=lambda d:d.lift/d.e).round(3))
it['firsth']=(it['first']-t0)/3600; it['lasth']=(it['last']-t0)/3600
print('items first seen >12h:',(it.firsth>12).sum(),' last seen <60h:',(it.lasth<60).sum())
it['grp']=np.select([it.firsth>12,it.lasth<60],['late_start','early_end'],'full')
print(it.groupby('grp').agg(c=('c','sum'),e=('e','sum'),k=('n','size'),n=('n','mean')).assign(lift=lambda d:d.c/d.e).round(3))
# catalog relation
it['incat']=it.valid_from.notna(); it['vt_end']=it.valid_to==cat.valid_to.max(); it['vf_start']=it.valid_from==cat.valid_from.min()
print(it.groupby(['incat','vf_start','vt_end']).agg(c=('c','sum'),e=('e','sum'),k=('n','size'),n=('n','mean'),lasth=('lasth','mean'),firsth=('firsth','mean')).assign(lift=lambda d:d.c/d.e).round(3))
unseen=cat[~cat.itemID.isin(it.itemID)]; print('unseen catalog items',len(unseen),' with vf>start',(unseen.valid_from>cat.valid_from.min()).sum(), ' catalog vf>start total',(cat.valid_from>cat.valid_from.min()).sum())
# age effect for late-start items, expected-adjusted
late=L[L.itemID.isin(it[it.firsth>12].itemID)].copy(); late['ab']=pd.cut(late.age,[-1,1,3,6,12,24,72])
print(late.groupby('ab').agg(c=('c','sum'),e=('e','sum'),n=('c','size')).assign(lift=lambda d:d.c/d.e).round(3))
# time to end for early-end
ee=L[L.itemID.isin(it[it.lasth<60].itemID)].copy(); ee['tl']=pd.cut((ee['last']-ee.timestamp)/3600,[-1,1,3,6,12,24,72])
print(ee.groupby('tl').agg(c=('c','sum'),e=('e','sum'),n=('c','size')).assign(lift=lambda d:d.c/d.e).round(3))
# all items: lift by day (item appeal drift) -> split-half vs cross-day correlation for items n>=40
L['day']=(L.timestamp-t0)//86400; L['odd']=(L.groupby('itemID').cumcount()%2)
big=it[it.n>=60].itemID; B=L[L.itemID.isin(big)]
d=B.groupby(['itemID','day']).agg(c=('c','sum'),e=('e','sum')); d['l']=d.c/d.e; d=d.l.unstack()
print('cross-day lift corr',d.corr().round(3))
o=B.groupby(['itemID','odd']).agg(c=('c','sum'),e=('e','sum')); o['l']=o.c/o.e; print('odd/even split corr',o.l.unstack().corr().iloc[0,1].round(3), 'n items',len(big))
# hour-of-day x item? position x item? slate size
# lift distribution: overdispersion
print('lift quantiles (n>=60)',it[it.n>=60].lift.quantile([.05,.25,.5,.75,.95,.99]).round(2).values)
