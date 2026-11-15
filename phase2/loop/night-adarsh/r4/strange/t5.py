# (A) pseudo-rounds inside round 2: does the best miss penalty move with the depth of game history (15 -> 21 -> 24 events)?
# (B) expiry: segment mix forecast for round 3 from state at the end of round 2 (round-2 catalogue validity windows).
import numpy as np, pandas as pd, sys, json
sys.path.insert(0,'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin'); sys.path.insert(0,'.')
pd.set_option('display.width',250)
from replay import R
D='C:/ta/data/'; S=1736812800; DAY=86400
fb=pd.read_parquet(D+'r2in/feedback_long.parquet'); cat=pd.read_parquet(D+'r2in/catalog.parquet')
lab=pd.read_csv(D+'r2lab/phase-2-round-2-labels.csv.gz'); lab=lab[(lab.timestamp>=S)&(lab.timestamp<S+5*DAY)]
vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
print('catalog valid_to quantiles rel. to r2 end (days):', ((cat.valid_to-(S+5*DAY))/DAY).quantile([0,.1,.25,.5,.75,.9,1]).round(1).to_dict())
print('item life (days) median', ((cat.valid_to-cat.valid_from)/DAY).median())
def events(df):
    g=df.groupby('event_id',sort=False); e=g.agg(user=('user_id','first'),t=('timestamp','first'),items=('itemID',tuple))
    c=df[df.clicked==1].drop_duplicates('event_id').set_index('event_id').itemID; e['click']=c.reindex(e.index); return e
E=pd.concat([events(fb),events(lab)])
evu={}
for u,t,it,c in zip(E.user,E.t,E['items'],E.click): evu.setdefault(u,[]).append((t,it,c if isinstance(c,str) else None))
for u in evu: evu[u].sort(key=lambda e:e[0])
MS=[0,0.03,0.05,0.075,0.1,0.15,0.2,0.3]
def state(Ev,cut):
    cnt={};shw={};lastc={};since={}
    for j,(t,ds,cc) in enumerate(Ev):
        if t>=cut: break
        for ci in set(ds):
            shw[ci]=shw.get(ci,0)+1
            if ci in lastc and ci!=cc: since[ci]=since.get(ci,0)+1
        if cc is not None: cnt[cc]=cnt.get(cc,0)+1; lastc[cc]=j; since[cc]=0
    return cnt,shw,lastc,since
def picks(cnt,shw,lastc,since,t):
    val=[ci for ci in cnt if ci in vf and vf[ci]<=t<vt[ci]]
    if not val: return None,'nohist'
    cs=sorted((cnt[c] for c in val),reverse=True); seg='1click' if cs[0]==1 else ('tie' if len(cs)>1 and cs[1]==cs[0] else 'fav')
    out={}
    for m in MS:
        def sc(ci):
            c=cnt[ci]; num=c-m*(shw.get(ci,c)-c); return ((num/(1+0.1*since.get(ci,0))) if num>0 else num, lastc[ci])
        out[m]=max(val,key=sc)
    out['ratio']=max(val,key=lambda ci:((cnt[ci]+1)/(shw.get(ci,cnt[ci])+14),cnt[ci],lastc[ci]))
    out['npos']=sum(1 for ci in val if cnt[ci]-0.1*(shw.get(ci,cnt[ci])-cnt[ci])>0)
    return out,seg
u_idx=pd.factorize(R.user)[0]; h=R.half.values; qd=R.q.values; ts=R.ts.values; users=R.user.values
def boot(d,den,B=300):
    gg=np.bincount(u_idx,weights=d,minlength=u_idx.max()+1); rng=np.random.default_rng(0); n=len(gg)
    return np.std([gg[rng.integers(0,n,n)].sum()/den for _ in range(B)])*100
def pseudo(T0,T1,cutday):
    cut=S+cutday*DAY; m=(ts>=S+T0*DAY)&(ts<S+T1*DAY); Q={k:np.zeros(len(R)) for k in MS+['ratio']}; ok=np.zeros(len(R),bool); npos0=[]; cache={}
    for i in np.where(m)[0]:
        u=users[i]
        if u not in cache: cache[u]=state(evu.get(u,[]),cut)
        p,seg=picks(*cache[u],ts[i])
        if p is None: continue
        ok[i]=True; npos0.append(p['npos']==0)
        for k in Q: Q[k][i]=qd[i].get(p[k],0.0)
    den=ok.sum(); r=[]
    for k in Q:
        d=np.where(ok,Q[k]-Q[0.1],0)
        r.append(dict(rule=k,off=Q[k][ok].mean()*100,d_vs_m01=d.sum()/den*100,se=boot(d,den),h0=d[h==0].sum()/(ok&(h==0)).sum()*100,h1=d[h==1].sum()/(ok&(h==1)).sum()*100))
    print(f'\nrows days {T0}-{T1}, history cut at day {cutday} (game events/user ~{15+3*cutday:.0f}); warm rows {den}; rows with no positive numerator {np.mean(npos0):.3f}')
    print(pd.DataFrame(r).set_index('rule').round(2).to_string())
pseudo(0,2,0); pseudo(2,4,2); pseudo(3,5,3); pseudo(3,5,0)
# (B) segment forecast for round 3
x=pd.read_pickle('rep_r2.pkl')
print('\nactual r2 seg mix:', x.seg.value_counts(normalize=True).round(3).to_dict())
us=sorted(evu); 
for nm,cut,tt in [('r2 start (check vs actual day 0)',S,S+1),('r2 mid',S,S+2.5*DAY),('r2 end',S,S+5*DAY-1),('r3 start',S+5*DAY,S+5*DAY+1),('r3 mid',S+5*DAY,S+7.5*DAY),('r3 end',S+5*DAY,S+10*DAY-1)]:
    c={}
    for u in us:
        st=state(evu[u],cut)
        if not st[1]: continue
        p,seg=picks(*st,tt); c[seg]=c.get(seg,0)+1
    n=sum(c.values()); print(nm,'users with history',n,{k:round(v/n,3) for k,v in sorted(c.items())})
