import pandas as pd, numpy as np, sys, collections, lightgbm as lgb, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',280)
Td=float(sys.argv[1]) if len(sys.argv)>1 else 2.0
R0=1736380800; T=R0+int(Td*86400)
ev=pd.read_pickle('ev.pkl'); d=pd.read_pickle(f'd_T{Td}.pkl'); rng=np.random.default_rng(3)
priors=[(0.1,0.3),(0.2,0.5),(0.3,1.0),(0.5,1.0),(0.5,2.0),(1.0,2.0),(1.0,4.0),(0.3,0.3)]
out={p:{} for p in priors}
for u,E in ev.items():
    H=[e for e in E if e[0]<T and e[2]]          # clicked events only, no outside option
    items=sorted({it for e in H for it in e[1]}); ix={it:k for k,it in enumerate(items)}
    if not items: continue
    c=np.zeros(len(items))
    for e in H: c[ix[e[2]]]+=1
    sl=[np.array([ix[it] for it in e[1]]) for e in H]
    for (a,b) in priors:
        w=np.full(len(items),a/b)
        for _ in range(30):
            den=np.zeros(len(items))
            for s in sl: den[s]+=1/w[s].sum()
            w=(c+a)/(den+b)
        for it,k in ix.items(): out[(a,b)][(u,it)]=w[k]
key=list(zip(d.user,d.item)); names=[]
for p in priors:
    n=f'cm_{p[0]}_{p[1]}'; names.append(n); d[n]=[out[p].get(k,p[0]/p[1]) for k in key]
pf='nshow nclk nshow_r1 nclk_r1 age_clk age_show skip_after lost_to last_out sum_inv rrank u_nev u_ncl u_nitems nclk_pre nshow_pre pop_ctr'.split()+['cm_0.3_1.0','cm_1.0_4.0']
par=dict(objective='binary',learning_rate=0.03,num_leaves=15,min_data_in_leaf=100,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1)
d['gbm3']=np.nan
for h in [0,1]:
    tr=d[(d.half==h)&d.on_slate]; te=d.half!=h
    d.loc[te,'gbm3']=lgb.train(par,lgb.Dataset(tr[pf],tr.won.astype(int)),300).predict(d.loc[te,pf])
R={'recent':-d.age_clk,'freq':d.nclk-d.age_clk/100,'gbm':d.gbm,'gbm3(+cm)':d.gbm3,'freq-.3lost':d.nclk-0.3*d.lost_to-d.age_clk/100,'freq-.5lost':d.nclk-0.5*d.lost_to-d.age_clk/100}
for n in names: R[n]=d[n]-d.age_clk/1e4
elig=d.nclk>0; P={}
for k,v in R.items():
    s=v.where(elig,-np.inf); P[k]=d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')[['user','item','on_slate','won','half','ehat']]
def row(k):
    x=P[k]; x=x.assign(est=np.where(x.on_slate,x.won.astype(float),x.ehat))
    res=dict(rule=k,onslate=x.on_slate.mean()*100,os_score=x.won.sum()/x.on_slate.sum()*100,off_pred=x.ehat[~x.on_slate].mean()*100,LB=x.won.mean()*100,EST=x.est.mean()*100)
    for nm in ['recent','freq']:
        bb=P[nm].loc[x.index]; be=np.where(bb.on_slate,bb.won.astype(float),bb.ehat)
        df=pd.DataFrame({'u':x.user,'d':x.est-be,'l':x.won.astype(float)-bb.won.astype(float)})
        gs=df.groupby('u').agg(s=('d','sum'),l=('l','sum'),n=('d','size')).values
        bs=np.array([(lambda s:(s[0]/s[2],s[1]/s[2]))(gs[rng.integers(0,len(gs),len(gs))].sum(0)) for _ in range(300)])
        res['dEST_'+nm[:3]]=df.d.mean()*100; res['se_'+nm[:3]]=bs[:,0].std()*100; res['dLB_'+nm[:3]]=df.l.mean()*100; res['seLB_'+nm[:3]]=bs[:,1].std()*100
        both=x.on_slate&bb.on_slate&(x.item!=bb.item)
        res['h2h_'+nm[:3]]=(x.won[both].mean()-bb.won[both].mean())*100; res['n_'+nm[:3]]=both.sum()
    for h in [0,1]: res[f'EST_h{h}']=x.est[x.half==h].mean()*100
    return res
print('T',Td); print(pd.DataFrame([row(k) for k in R]).round(2).to_string())
d.to_pickle(f'd_T{Td}.pkl'); pd.to_pickle(P,f'P3_T{Td}.pkl')
