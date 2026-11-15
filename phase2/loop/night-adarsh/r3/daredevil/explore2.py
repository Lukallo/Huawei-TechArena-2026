import pandas as pd, numpy as np, collections
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'
ev=pd.read_pickle(H+'ev.pkl'); R0=1736380800; DAY=86400
cold={u:E for u,E in ev.items() if all(e[3] for e in E)}
print('cold users',len(cold),'rows',sum(len(E) for E in cold.values()))
# global item stats among cold users
sh=collections.Counter(); ck=collections.Counter()
for E in cold.values():
    for e in E:
        for it in e[1]: sh[it]+=1
        if e[2]: ck[e[2]]+=1
top=[it for it,_ in sh.most_common(12)]
print('top shown items among cold: share of rows shown, clicks/shown, share of all cold clicks')
N=sum(len(E) for E in cold.values()); C=sum(ck.values())
for it in top: print('  ',it[:6] if isinstance(it,str) else it, round(sh[it]/N,3), round(ck[it]/sh[it],3), round(ck[it]/C,3))
print('distinct items shown to cold', len(sh), 'clicked', len(ck))
# per row-index table
rec=[]
for u,E in cold.items():
    ex=collections.Counter(); cl=collections.Counter()
    for k,e in enumerate(E):
        ts,sl,c,_,rid,ours=e
        for it in sl:
            rec.append((u,k,int((ts-R0)//DAY),it,ex[it],cl[it],int(c==it),int(it==ours),len(sl),sum(cl.values()),top.index(it) if it in top else 99))
        for it in sl: ex[it]+=1
        if c: cl[c]+=1
d=pd.DataFrame(rec,columns='u k day item nexp nclk y ours L totclk rank'.split())
d.to_pickle('cold_long.pkl')
pd.set_option('display.width',250)
print('\nP(click item) by prior exposures, never clicked before')
g=d[d.nclk==0].groupby(d.nexp.clip(upper=10)).y.agg(['size','mean']); print(g.round(3).T)
print('\nP(click item) by prior exposures, marginal (any click history)')
g=d.groupby(d.nexp.clip(upper=10)).y.agg(['size','mean']); print(g.round(3).T)
print('\nP(click item) by prior clicks (nclk)')
g=d.groupby(d.nclk.clip(upper=5)).y.agg(['size','mean']); print(g.round(3).T)
print('\nfirst exposure (nexp=0) click rate by user row index k')
g=d[d.nexp==0].groupby(d.k).y.agg(['size','mean']); print(g.round(3).T)
print('\nfirst exposure click rate by k, split by whether user has clicked anything so far')
g=d[d.nexp==0].groupby([d.totclk.clip(upper=1),d.k]).y.agg(['size','mean']); print(g.round(3).T)
print('\nfirst exposure click rate by item rank (top shown items), k>=3')
g=d[(d.nexp==0)&(d.k>=3)].groupby('rank').y.agg(['size','mean']); print(g.round(3).T)
print('\nfirst exposure click rate by item rank, k<3')
g=d[(d.nexp==0)&(d.k<3)].groupby('rank').y.agg(['size','mean']); print(g.round(3).T)
print('\nour r1 offer for cold: P(click ours) by k; and row click rate by k')
g=d[d.ours==1].groupby('k').y.agg(['size','mean']); print(g.round(3).T)
rows=d.groupby(['u','k']).y.max().groupby('k').mean(); print(rows.round(3).values)
print('\nour offer nexp dist', d[d.ours==1].nexp.clip(upper=10).value_counts().sort_index().values)
