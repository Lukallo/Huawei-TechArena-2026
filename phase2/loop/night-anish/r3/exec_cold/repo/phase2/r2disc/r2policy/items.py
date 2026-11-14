import pandas as pd, numpy as np, collections, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800; ev=pd.read_pickle('ev.pkl')
cat=pd.read_csv(I+'catalog.csv').set_index('itemID')
zp={u for u,E in ev.items() if not any(e[2] for e in E if e[3]==0)}
rows=[]
for u,E in ev.items():
    pc={e[2] for e in E if e[2] and e[3]==0}
    for e in E:
        if e[3]:
            for it in e[1]: rows.append((u,e[0],it,e[2]==it,e[2] is not None,u in zp,it in pc,len(e[1])))
x=pd.DataFrame(rows,columns='u ts item won clicked cold pastclk size'.split())
x['new']=x.item.map(cat.valid_from)>R0
g=x.groupby('item').agg(app=('won','size'),app_c=('clicked','sum'),wins=('won','sum'),users=('u','nunique'),new=('new','first'),pastshare=('pastclk','mean'))
g['winrate']=g.wins/g.app_c; g['ctr']=g.wins/g.app
g['short']=[i[-6:] for i in g.index]
print('items on R1 slates',len(g)); print(g.sort_values('app',ascending=False).head(12).drop(columns=[]).round(3).to_string(index=False))
print('new items (valid_from>R0):'); print(x.groupby('new').agg(n=('won','size'),ctr=('won','mean')).to_string())
# non-past-click offers: by item appearance bucket
np_=x[~x.pastclk]
np_['appb']=pd.cut(np_.item.map(g.app),[0,5,20,100,1000,1e6])
print('non-past-click slate entries, ctr by item appearances'); print(np_.groupby('appb').agg(n=('won','size'),ctr=('won','mean'),items=('item','nunique')).round(4).to_string())
print('cold users: entries'); c=x[x.cold&x.clicked]
gc=c.groupby('item').agg(app_c=('won','size'),wins=('won','sum')); gc['wr']=gc.wins/gc.app_c; gc['short']=[i[-6:] for i in gc.index]
print(gc.sort_values('wins',ascending=False).head(10).round(3).to_string(index=False))
print('cold clicked rows',c.groupby(['u','ts']).ngroups, 'winner is non-top2 share', 1-gc.sort_values('app_c',ascending=False).wins.head(2).sum()/c.won.sum())
# cold users: is winner a item clicked earlier in R1 by that user? (repeat)
# warm rows: non-past-click winners: were they ever shown to the user pre-round?
# high-winrate items among non-pastclick entries with decent support
g2=np_[np_.clicked].groupby('item').agg(app_c=('won','size'),wins=('won','sum'),users=('u','nunique')); g2['wr']=g2.wins/g2.app_c
print('non-pastclick entries on clicked slates: items with app_c>=30 by winrate'); print(g2[g2.app_c>=30].sort_values('wr',ascending=False).head(10).round(3).to_string(index=False))
print('distribution of wr for items app_c>=30:',g2[g2.app_c>=30].wr.describe().round(3).to_dict())
print('overall non-pastclick entry winrate on clicked slates',np_[np_.clicked].won.mean(),' pastclick entry',x[x.pastclk&x.clicked].won.mean())
