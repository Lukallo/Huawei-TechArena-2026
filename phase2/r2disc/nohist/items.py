import pandas as pd, numpy as np, collections, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I2='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/'; I1='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800; R1=1736812800; R2=1737244800
ev=pd.read_pickle(S+'r2policy/ev.pkl')  # (ts, slate, click, is_r1, rowid, ours)
c2=pd.read_csv(I2+'catalog.csv').set_index('itemID'); c1=pd.read_csv(I1+'catalog.csv').set_index('itemID')
nopre={u for u,E in ev.items() if not any(e[3]==0 for e in E)}
rows=[]
for u,E in ev.items():
    pc=set(); 
    for e in E:
        if e[3]:
            for it in e[1]: rows.append((u,e[0],it,e[2]==it,e[2] is not None,u in nopre,it in pc,len(e[1]),e[5]==it))
        if e[2]: pc.add(e[2])
x=pd.DataFrame(rows,columns='u ts item won clicked nopre pastclk size ours'.split())
x['day']=(x.ts-R0)//86400
print('nopre users',len(nopre))
n=x[x.nopre]
print('nopre: ours wins / clicked slates', n[n.ours&n.clicked].won.sum()/n[n.clicked].groupby(['u','ts']).ngroups)
g=n.groupby('item').agg(app=('won','size'),app_c=('clicked','sum'),wins=('won','sum'),users=('u','nunique'),past=('pastclk','mean'),ours=('ours','mean'))
g['wr']=g.wins/g.app_c; g['ctr']=g.wins/g.app
g['vf1']=(c1.valid_from.reindex(g.index)-R0)/86400; g['vt1']=(c1.valid_to.reindex(g.index)-R0)/86400
g['vf2']=(c2.valid_from.reindex(g.index)-R1)/86400; g['vt2']=(c2.valid_to.reindex(g.index)-R1)/86400
g['short']=[i[4:10] for i in g.index]
print('items on nopre slates',len(g),'total entries',g.app.sum(),'nopre clicked slates',n[n.clicked].groupby(['u','ts']).ngroups)
print(g.sort_values('app',ascending=False).head(25).round(3).to_string(index=False))
print('by wins'); print(g.sort_values('wins',ascending=False).head(15).round(3).to_string(index=False))
# same items among warm users, non-past-click entries
w=x[~x.nopre&~x.pastclk]; gw=w.groupby('item').agg(app=('won','size'),app_c=('clicked','sum'),wins=('won','sum')); gw['wr']=gw.wins/gw.app_c; gw['ctr']=gw.wins/gw.app
top=g.sort_values('app',ascending=False).head(12).index
print('warm non-pastclick entries, same top items'); print(gw.reindex(top).assign(short=[i[4:10] for i in top]).round(3).to_string(index=False))
# per day for top 6
for it in top[:8]:
    d=n[n.item==it].groupby('day').agg(app=('won','size'),app_c=('clicked','sum'),wins=('won','sum'))
    print(it[4:10], ' '.join(f"d{k}:{r.app}/{r.app_c}/{r.wins}" for k,r in d.iterrows()))
# is nopre user's winner an earlier in-round click of theirs?
nc=n[n.clicked&n.won]; print('nopre winners: share that was earlier in-round click of same user',nc.pastclk.mean(),' rows where a past in-round click on slate', n[n.clicked].groupby(['u','ts']).pastclk.any().mean())
print('nopre slates sizes',n.groupby(['u','ts']).size().value_counts(normalize=True).sort_index().round(3).to_dict())
# first row vs later rows of nopre users
n['k']=n.groupby('u').ts.rank(method='dense')
s=n.groupby(['u','ts']).agg(k=('k','first'),size=('won','size'),clicked=('clicked','first'),ourw=('ours',lambda v:0)).reset_index()
s['kb']=pd.cut(s.k,[0,1,2,3,5,8,11,15]); print(s.groupby('kb').agg(n=('size','size'),size=('size','mean'),click=('clicked','mean')).round(3).to_string())
