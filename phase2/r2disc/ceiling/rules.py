# test new-angle rules vs shipped, emulated round 2 at T=3 (select) and T=4 (confirm)
import pandas as pd, numpy as np, collections, sys
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv(I+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
rng=np.random.default_rng(3)
def run(Td):
    T=R0+int(Td*86400)
    # global item stats from round-1 events before T (pooled slates): shows, wins, and for users without a prior click on it
    sh=collections.Counter(); wi=collections.Counter(); us=collections.defaultdict(set)
    for u,E in ev.items():
        for ts,sl,c,r1,_,_ in E:
            if ts>=T or not r1: continue
            for it in sl: sh[it]+=1; us[it].add(u)
            if c: wi[c]+=1
    gw={it:(wi[it]+1)/(sh[it]+20) for it in sh}      # global win rate per show, shrunk
    cov={it:len(us[it]) for it in sh}
    glist=sorted(gw,key=lambda it:-gw[it]*(cov[it]>=500))[:30]   # consensus items: broad coverage, best win rate
    out=[]
    for u,E in ev.items():
        n=collections.Counter(); last={}
        for ts,sl,c,r1,_,_ in E:
            if ts>=T: break
            if c: n[c]+=1; last[c]=ts
        for ts,sl,c,r1,rowid,ours in E:
            if ts<T or not r1 or c is None: continue
            V=[it for it in n if vf.get(it,9e18)<=ts<vt.get(it,0)]; sls=set(sl)
            G=next((it for it in glist if vf.get(it,9e18)<=ts<vt.get(it,0)),ours)
            P={}
            if V:
                F=max(V,key=lambda it:(n[it],last[it])); P['ship']=F
                P['tie_gw']=max(V,key=lambda it:(n[it],gw.get(it,0),last[it]))
                P['tie_cov']=max(V,key=lambda it:(n[it],cov.get(it,0),last[it]))
                for lam in (2,5,10): P[f'n+{lam}gw']=max(V,key=lambda it:(n[it]+lam*gw.get(it,0),last[it]))
                P['top1->G']=G if n[F]==1 else F
                P['top1->ours']=ours if n[F]==1 else F
                P['top<=2->G']=G if n[F]<=2 else F
                P['nopast->G']=F
            else:
                for k in ('ship','tie_gw','tie_cov','n+2gw','n+5gw','n+10gw','top1->G','top1->ours','top<=2->G'): P[k]=ours
                P['nopast->G']=G
            r=dict(user=u,topn=n[P['ship']] if V else 0,hasV=bool(V))
            for k,it in P.items(): r[k+'|it']=it; r[k+'|on']=it in sls; r[k+'|won']=it==c
            out.append(r)
    d=pd.DataFrame(out); names=[c[:-3] for c in d.columns if c.endswith('|on')]
    print(f'--- T={Td} clicked rows {len(d)}; consensus G top3 gw:',[round(gw[i],3) for i in glist[:3]],[cov[i] for i in glist[:3]])
    res=[]
    for k in names:
        diff=d[k+'|it']!=d['ship|it']; dl=d[k+'|won'].astype(float)-d['ship|won'].astype(float)
        g=pd.DataFrame({'u':d.user,'dl':dl}).groupby('u').dl.agg(['sum','size']).values
        bs=[(lambda s:s[0]/s[1])(g[rng.integers(0,len(g),len(g))].sum(0)) for _ in range(300)]
        both=diff&d[k+'|on']&d['ship|on']
        res.append(dict(rule=k,on=100*d[k+'|on'].mean(),os=100*d[k+'|won'].sum()/d[k+'|on'].sum(),LB=100*d[k+'|won'].mean(),dLB=100*dl.mean(),se=100*np.std(bs),ndiff=diff.sum(),
                        diff_on_new=100*d[k+'|on'][diff].mean() if diff.any() else np.nan,diff_on_ship=100*d['ship|on'][diff].mean() if diff.any() else np.nan,
                        os_new_diff=100*d[k+'|won'][diff].sum()/max(1,d[k+'|on'][diff].sum()),os_ship_diff=100*d['ship|won'][diff].sum()/max(1,d['ship|on'][diff].sum()),
                        n_both=both.sum(),h2h_new=100*d[k+'|won'][both].mean() if both.any() else np.nan,h2h_ship=100*d['ship|won'][both].mean() if both.any() else np.nan))
    print(pd.DataFrame(res).round(2).to_string())
pd.set_option('display.width',280)
for Td in [3.0,4.0]: run(Td)
