import pandas as pd, numpy as np, sys, collections, lightgbm as lgb, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
Td=float(sys.argv[1]) if len(sys.argv)>1 else 2.0
R0=1736380800; T=R0+int(Td*86400)
ev=pd.read_pickle('ev.pkl'); d=pd.read_pickle(f'd_T{Td}.pkl'); rng=np.random.default_rng(2)
# item popularity from history < T
pc=collections.Counter(); ps=collections.Counter()
for u,E in ev.items():
    for e in E:
        if e[0]>=T: break
        for it in e[1]: ps[it]+=1
        if e[2]: pc[e[2]]+=1
d['pop_c']=d.item.map(pc).fillna(0); d['pop_s']=d.item.map(ps).fillna(0); d['pop_ctr']=(d.pop_c+1)/(d.pop_s+5)
# per-user MNL (MM), several priors
priors=[(0.3,1.0),(0.5,1.0),(0.5,2.0),(1.0,2.0),(0.2,0.5),(1.0,4.0)]
out={p:{} for p in priors}
for u,E in ev.items():
    H=[e for e in E if e[0]<T]
    items=sorted({it for e in H for it in e[1]}); ix={it:k for k,it in enumerate(items)}
    if not items: continue
    c=np.zeros(len(items)); 
    for e in H:
        if e[2]: c[ix[e[2]]]+=1
    sl=[np.array([ix[it] for it in e[1]]) for e in H]
    for (a,b) in priors:
        w=np.full(len(items),a/b)
        for _ in range(25):
            den=np.zeros(len(items))
            for s in sl: den[s]+=1/(1+w[s].sum())
            w=(c+a)/(den+b)
        for it,k in ix.items(): out[(a,b)][(u,it)]=w[k]
key=list(zip(d.user,d.item))
for p in priors: d[f'mnl_{p[0]}_{p[1]}']=[out[p].get(k,np.nan) for k in key]
# competitor features for evaluator (exclude candidate itself)
g=d[d.on_slate].groupby('rowid')
tot_nclk=g.nclk.sum(); cnt_pc=g.apply(lambda x:(x.nclk>0).sum()); mx=g.nclk.max()
d['oth_nclk']=d.rowid.map(tot_nclk).fillna(0)-np.where(d.on_slate,d.nclk,0)
d['oth_pc']=d.rowid.map(cnt_pc).fillna(0)-np.where(d.on_slate&(d.nclk>0),1,0)
d['size_wo']=d.slate_size-d.on_slate.astype(int)   # slate size excluding candidate
pf='nshow nclk nshow_r1 nclk_r1 age_clk age_show skip_after lost_to last_out sum_inv rrank u_nev u_ncl u_nitems nclk_pre nshow_pre'.split()
efeat=pf+['pop_c','pop_s','pop_ctr','oth_nclk','oth_pc','size_wo','mnl_0.5_1.0']
polf=pf+['pop_ctr','mnl_0.5_1.0','mnl_1.0_4.0']
par=dict(objective='binary',learning_rate=0.03,num_leaves=15,min_data_in_leaf=100,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1)
d['ehat']=np.nan; d['gbm2']=np.nan
for h in [0,1]:
    tr=d[(d.half==h)&d.on_slate]; te=d.half!=h
    d.loc[te,'ehat']=lgb.train(par,lgb.Dataset(tr[efeat],tr.won.astype(int)),400).predict(d.loc[te,efeat])
    d.loc[te,'gbm2']=lgb.train(par,lgb.Dataset(tr[polf],tr.won.astype(int)),300).predict(d.loc[te,polf])
R={'recent':-d.age_clk,'freq':d.nclk-d.age_clk/100,'gbm':d.gbm,'gbm2(+pop,mnl)':d.gbm2,'lin':d.lin,'freq-.5lost':d.nclk-0.5*d.lost_to-d.age_clk/100,'freq-1lost':d.nclk-1.0*d.lost_to-d.age_clk/100}
for p in priors: R[f'mnl_{p[0]}_{p[1]}']=d[f'mnl_{p[0]}_{p[1]}']
elig=d.nclk>0; P={}
for k,v in R.items():
    s=v.where(elig,-np.inf); P[k]=d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')[['user','item','on_slate','won','half','ehat']]
def row(k):
    x=P[k]; b=P['recent']; f=P['freq']
    x=x.assign(est=np.where(x.on_slate,x.won.astype(float),x.ehat))
    res=dict(rule=k,onslate=x.on_slate.mean()*100,os_score=x.won.sum()/x.on_slate.sum()*100,os_pred=x.ehat[x.on_slate].mean()*100,off_pred=x.ehat[~x.on_slate].mean()*100,LB=x.won.mean()*100,EST=x.est.mean()*100)
    for nm,bb in [('rec',b),('freq',f)]:
        be=np.where(bb.on_slate,bb.won.astype(float),bb.ehat)
        df=pd.DataFrame({'u':x.user,'d':x.est-pd.Series(be,index=bb.index).loc[x.index].values})
        gs=df.groupby('u').d.agg(['sum','size']).values
        bs=[(lambda s:s[0]/s[1])(gs[rng.integers(0,len(gs),len(gs))].sum(0)) for _ in range(300)]
        res['dEST_'+nm]=df.d.mean()*100; res['se_'+nm]=np.std(bs)*100
        both=x.on_slate&bb.on_slate.loc[x.index]&(x.item!=bb.item.loc[x.index])
        res['h2h_'+nm]=(x.won[both].mean()-bb.won.loc[x.index][both].mean())*100; res['n_'+nm]=both.sum()
    # by half
    for h in [0,1]: res[f'EST_h{h}']=x.est[x.half==h].mean()*100
    return res
print('T',Td); print(pd.DataFrame([row(k) for k in R]).round(2).to_string())
d.to_pickle(f'd_T{Td}.pkl'); pd.to_pickle(P,f'P2_T{Td}.pkl')
