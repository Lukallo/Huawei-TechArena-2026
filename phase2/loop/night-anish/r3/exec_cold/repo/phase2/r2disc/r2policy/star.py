import pandas as pd, numpy as np, collections, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800; ev=pd.read_pickle('ev.pkl')
cat=pd.read_csv(I+'catalog.csv').set_index('itemID')
# pre-round global stats
ps=collections.Counter(); pc=collections.Counter()
for E in ev.values():
    for e in E:
        if e[3]==0:
            for it in e[1]: ps[it]+=1
            if e[2]: pc[e[2]]+=1
rows=[]
for u,E in ev.items():
    npre=sum(1 for e in E if e[2] and e[3]==0); pcs={e[2] for e in E if e[2] and e[3]==0}; shown={it for e in E if e[3]==0 for it in e[1]}
    for e in E:
        if e[3] and e[2]:
            npc=len(pcs&set(e[1]))
            for it in e[1]: rows.append((u,(e[0]-R0)//86400,it,e[2]==it,npre,npc,it in pcs,it in shown,len(e[1]),e[5]==it))
x=pd.DataFrame(rows,columns='u day item won npre npc_on pastclk shown size ours'.split())
g=x[~x.pastclk].groupby('item').agg(app=('won','size'),wr=('won','mean'))
stars=g[(g.app>=100)].sort_values('wr',ascending=False).head(4)
print(stars.round(3).assign(pre_shows=[ps[i] for i in stars.index],pre_clicks=[pc[i] for i in stars.index],vf=[cat.valid_from[i]-R0 for i in stars.index],vt=[cat.valid_to[i]-R0 for i in stars.index]).reset_index(drop=True).to_string())
print('pre-round ctr rank of stars among items with >=200 shows:'); pr=pd.Series({i:pc[i]/ps[i] for i in ps if ps[i]>=200}).rank(ascending=False); print([ (int(pr.get(i,-1)),len(pr)) for i in stars.index])
top2=x.groupby('item').size().sort_values(ascending=False).index[:2]
for nm,it in [('star1',stars.index[0]),('star2',stars.index[1]),('top1',top2[0]),('top2',top2[1])]:
    s=x[(x.item==it)&~x.pastclk]
    print('==',nm,'non-pastclick entries on clicked slates n',len(s),'we offered it share',s.ours.mean().round(3))
    print(' by day',s.groupby('day').won.agg(['mean','size']).round(3).to_dict('index'))
    print(' by user pre-click count',s.groupby(s.npre.clip(upper=3)).won.agg(['mean','size']).round(3).to_dict('index'))
    print(' by # user past clicks on slate',s.groupby(s.npc_on.clip(upper=2)).won.agg(['mean','size']).round(3).to_dict('index'))
    print(' by shown pre-round (not clicked)',s.groupby('shown').won.agg(['mean','size']).round(3).to_dict('index'))
    print(' by slate size',s.groupby(s['size'].clip(upper=6)).won.agg(['mean','size']).round(3).to_dict('index'))
# on slates containing star1: who wins: star, past click, other
s1=stars.index[0]; rs=x[x.item==s1][['u','day']].assign(k=1)
