# frozen emulation: weak-history rows -> hot item H (chosen from history only), for users never SHOWN H before T
import pandas as pd, numpy as np, collections
pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv('C:/Users/luka/Documents/Huawei/phase-2-round-1-input/catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
rng=np.random.default_rng(0); allr=[]
for Td in [2.0,3.0,4.0]:
    T=R0+int(Td*86400)
    # first-exposure win rate on clicked slates, from R1 events < T
    fe_n=collections.Counter(); fe_w=collections.Counter()
    st={}
    for u,E in ev.items():
        n=collections.Counter(); last={}; shown=set()
        for ts,sl,c,r1,_,_ in E:
            if ts>=T: break
            if r1 and c:
                for it in sl:
                    if it not in shown: fe_n[it]+=1; fe_w[it]+=(c==it)
            shown|=set(sl)
            if c: n[c]+=1; last[c]=ts
        st[u]=(n,last,shown)
    hl=sorted([it for it in fe_n if fe_n[it]>=150],key=lambda it:-fe_w[it]/fe_n[it])[:3]
    print(f'T={Td} hot list (first-exposure win rate on clicked slates, n):',[(h[-6:],round(fe_w[h]/fe_n[h],3),fe_n[h]) for h in hl])
    for u,E in ev.items():
        n,last,shown=st[u]
        for ts,sl,c,r1,rowid,ours in E:
            if ts<T or not r1 or c is None: continue
            V=[it for it in n if vf.get(it,9e18)<=ts<vt.get(it,0)]
            F=max(V,key=lambda it:(n[it],last[it])) if V else ours
            Hc=[h for h in hl if h not in shown and vf[h]<=ts<vt[h]]
            if not Hc: continue
            h=Hc[0]
            allr.append(dict(T=Td,user=u,topn=min(n[F],4) if V else 0,H_on=h in sl,H_won=c==h,F_on=F in sl,F_won=c==F))
d=pd.DataFrame(allr)
for Td,x in list(d.groupby('T'))+[('all',d)]:
    g=x.groupby('topn').agg(rows=('H_on','size'),H_on=('H_on','mean'),F_on=('F_on','mean'),F_LB=('F_won','mean'))
    g['F_os']=x[x.F_on].groupby('topn').F_won.mean(); y=x[x.H_on]
    g['nH']=y.groupby('topn').size(); g['H_os']=y.groupby('topn').H_won.mean(); g['F_LB_sameRows']=y.groupby('topn').F_won.mean()
    print('T',Td,'(rows = clicked test rows of users never shown H; topn 0 = no valid past click -> F is lane A)'); print(g.round(3).to_string())
# bootstrap H_os - F_os for topn in {0,1} and {2}
for tn in ([0,1],[2],[3]):
    x=d[d.topn.isin(tn)]; us=x.user.unique(); gs={u:g for u,g in x.groupby('user')}
    def stat(z): return z[z.H_on].H_won.mean()-z[z.F_on].F_won.mean()
    bs=[]
    for _ in range(200):
        z=pd.concat([gs[u] for u in rng.choice(us,len(us))]); bs.append(stat(z))
    print('topn',tn,'H_os - F_os = %.3f (user-bootstrap se %.3f), H on-slate rows %d'%(stat(x),np.std(bs),x.H_on.sum()))
