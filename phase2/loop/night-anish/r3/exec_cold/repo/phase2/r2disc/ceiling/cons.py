import pandas as pd, numpy as np, collections
pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
c1=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv').set_index('itemID')
c2=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-2-input/catalog.csv').set_index('itemID')
rows=[]
for u,E in ev.items():
    n=collections.Counter(); pre=set()
    for ts,sl,c,r1,_,_ in E:
        if r1:
            for it in sl: rows.append((it,u,int((ts-R0)//86400),c==it,n[it],it in pre,len(sl),c is not None))
        if c:
            n[c]+=1
            if not r1: pre.add(c)
d=pd.DataFrame(rows,columns='item user day won nprev preclk size clicked'.split())
g=d.groupby('item').agg(shows=('won','size'),users=('user','nunique'),wins=('won','sum'),preclk=('preclk','mean'))
g['wr']=g.wins/g.shows; g['wr_given_click']=g.wins/d[d.clicked].groupby('item').size()
g['wr0']=d[d.nprev==0].groupby('item').won.mean()   # win rate per show for users with no prior click on it
g['wr0_click']=d[(d.nprev==0)&d.clicked].groupby('item').won.mean()
g['n0']=d[d.nprev==0].groupby('item').size()
g['vf_day']=(c1.valid_from.reindex(g.index)-R0)/86400; g['vt_day']=(c1.valid_to.reindex(g.index)-R0)/86400
g['in_r2']=g.index.isin(c2.index); g['r2_vt_day']=(c2.valid_to.reindex(g.index)-R0)/86400
print('distinct items on R1 slates',len(g),'; entries',len(d),'; items with >=1000 users:',(g.users>=1000).sum(),' share of entries they take %.1f'%(100*g[g.users>=1000].shows.sum()/len(d)))
print('entries share: user pre-round click %.1f'%(100*d.preclk.mean()))
t=g[g.users>=300].sort_values('wr0_click',ascending=False).head(25).copy(); t.index=[i[-6:] for i in t.index]
print(t.round(3).to_string())
top=g[g.users>=300].sort_values('wr0_click',ascending=False).index[:6]
x=d[d.item.isin(top)&d.clicked&(d.nprev==0)]; x=x.assign(item=x.item.str[-6:])
print('win rate | clicked slate, no prior click on item, by day (n)'); print(x.groupby(['item','day']).won.agg(['size','mean']).unstack().round(2).to_string())
# users shown per day
y=d[d.item.isin(top)].assign(item=lambda z:z.item.str[-6:]); print('distinct users shown by day'); print(y.groupby(['item','day']).user.nunique().unstack().to_string())
