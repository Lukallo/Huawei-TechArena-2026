import pandas as pd, numpy as np, collections, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
R0=1736380800; ev=pd.read_pickle('ev.pkl')
rows=[]; ent=[]
for u,E in ev.items():
    pre=[e for e in E if e[3]==0]; r1=[e for e in E if e[3]==1]
    cnt=collections.Counter(e[2] for e in pre if e[2]); last={e[2]:e[0] for e in pre if e[2]}
    pcs=set(cnt); fav=max(cnt,key=lambda i:(cnt[i],last[i])) if cnt else None
    seen=collections.Counter(); clk=collections.Counter()
    for k,e in enumerate(r1):
        day=(e[0]-R0)//86400
        rows.append((u,day,k,len(e[1]),e[2] is not None,len(pcs&set(e[1])),fav in e[1] if fav else None,(e[2]==fav) if fav else None,len(pcs)))
        for it in e[1]:
            ent.append((u,day,k,it,e[2]==it,e[2] is not None,it in pcs,seen[it],clk[it],it==fav,len(e[1])))
            seen[it]+=1
        if e[2]: clk[e[2]]+=1
x=pd.DataFrame(rows,columns='u day k size clicked npc_on fav_on fav_won npcs'.split())
print(x.groupby('day').agg(size=('size','mean'),click=('clicked','mean'),npc_on=('npc_on','mean')).round(3).to_string())
w=x[(x.npcs>0)&x.clicked&(x.fav_on==True)]
print('pre-round favourite (most-clicked pre) win rate when on clicked slate, by day:',w.groupby('day').fav_won.mean().round(3).to_dict(), 'on-slate share by day', x[(x.npcs>0)&x.clicked].groupby('day').fav_on.mean().round(3).to_dict())
e=pd.DataFrame(ent,columns='u day k item won clicked pastclk seen clk fav size'.split()); e=e[e.clicked]
top2=e.groupby('item').size().sort_values(ascending=False).index[:2]
t=e[e.item.isin(top2)&~e.pastclk]
print('top2 items (non-past-click): win by prior R1 clicks on it by this user'); print(t.groupby(t.clk.clip(upper=4)).won.agg(['mean','size']).round(3).to_string())
print('top2: prior clicks==0, by row index k (exposures without click)'); print(t[t.clk==0].groupby(pd.cut(t[t.clk==0].k,[-1,0,2,5,9,15])).won.agg(['mean','size']).round(3).to_string())
p=e[e.pastclk]
print('past-click items: win by prior R1 exposures(seen) x prior R1 clicks'); print(p.groupby([p.seen.clip(upper=6),p.clk.clip(upper=3)]).won.agg(['mean','size']).round(3).unstack().to_string())
n=e[~e.pastclk&~e.item.isin(top2)]
print('other non-past-click items: by prior R1 clicks'); print(n.groupby(n.clk.clip(upper=4)).won.agg(['mean','size']).round(3).to_string())
print(' ... clk==0 by seen'); print(n[n.clk==0].groupby(n[n.clk==0].seen.clip(upper=6)).won.agg(['mean','size']).round(3).to_string())
