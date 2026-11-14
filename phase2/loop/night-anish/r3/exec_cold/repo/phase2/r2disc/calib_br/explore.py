import pandas as pd, numpy as np, collections
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
ev=pd.read_pickle(S+'r2policy/ev.pkl')
R0=1736380800
print(type(ev), len(ev)); u=next(iter(ev)); print(len(ev[u]), [type(x) for x in ev[u][0]])
# per (user,item) rival frequency: share of user's pooled slates with ours!=item that contain item
rows=[]
for u,E in ev.items():
    P=[e for e in E if e[3]]
    if not P: continue
    cnt=collections.Counter(); den=collections.Counter(); oc=collections.Counter()
    for e in P:
        for it in set(e[1]):
            if it!=e[5]: cnt[it]+=1
        oc[e[5]]+=1
    n=len(P)
    for k,e in enumerate(P):
        o=e[5]
        if o is None or o not in e[1]: continue
        fr=cnt[o]/max(n-oc[o],1) if n-oc[o]>0 else np.nan
        rows.append((u,e[0],len(e[1]),fr,n-oc[o],e[2] is not None,e[2]==o, list(e[1]).index(o)))
d=pd.DataFrame(rows,columns=['u','ts','size','fr','nother','clk','won','pos'])
print(len(d), 'ours on slate; nother==0 share', (d.nother==0).mean())
print(d.fr.describe())
print(pd.cut(d.fr,[-1,0,0.05,0.2,0.5,0.8,0.95,1]).value_counts(sort=False))
d['b']=pd.cut(d.fr,[-1,0,0.05,0.2,0.5,0.8,0.95,1])
print(d.groupby('b',observed=True).agg(n=('won','size'),size=('size','mean'),clk=('clk','mean'),won=('won','mean')))
print('position of ours | fr==0:', d[d.fr==0].pos.value_counts(normalize=True).head(8).round(3).to_dict())
print('rel pos', (d[d.fr==0].pos/(d[d.fr==0]['size']-1).clip(lower=1)).describe())
# position effect in general: click by position
pc=collections.Counter(); pn=collections.Counter()
for u,E in ev.items():
    for e in E:
        if e[3] and e[2] is not None and len(e[1])==5:
            pn[list(e[1]).index(e[2])]+=1
print('click pos among size-5 clicked slates', dict(sorted(pn.items())))
