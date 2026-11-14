import pandas as pd, numpy as np, sys, hashlib, lightgbm as lgb
pd.set_option('display.width',250)
Td=float(sys.argv[1]) if len(sys.argv)>1 else 2.0
d=pd.read_pickle(f'cand_T{Td}.pkl')
d=d[d.row_clicked].copy()
d['age_clk']=np.where(d.nclk>0,(d['T']-d.last_clk)/86400,99.)
d['age_show']=(d['T']-d.last_show)/86400
d['nclk_pre']=d.nclk-d.nclk_r1; d['nshow_pre']=d.nshow-d.nshow_r1
d['half']=d.user.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
d['ctr_r1']=(d.nclk_r1+0.3)/(d.nshow_r1+2)
d['dt']=(d.ts-d['T'])/86400
rng=np.random.default_rng(0)
R={}
R['recent']=-d.age_clk
R['freq_tie_recent']=d.nclk-d.age_clk/100
R['r1freq_then_recent']=d.nclk_r1*10-d.age_clk
for h in [0.5,1,2,4]:
    pass
R['w_r1x2']=d.nclk_pre+2*d.nclk_r1-d.age_clk/100
R['w_r1x3']=d.nclk_pre+3*d.nclk_r1-d.age_clk/100
R['freq_minus_skip.2']=d.nclk-0.2*d.skip_after-d.age_clk/100
R['freq_minus_skip.5']=d.nclk-0.5*d.skip_after-d.age_clk/100
R['w2_minus_.1nonclk']=d.nclk_pre+2*d.nclk_r1-0.1*(d.nshow-d.nclk)-d.age_clk/100
R['w2_minus_.25nonclk']=d.nclk_pre+2*d.nclk_r1-0.25*(d.nshow-d.nclk)-d.age_clk/100
R['smoothed_ctr(c+.5)/(n+3)']=(d.nclk+0.5)/(d.nshow+3)
R['clk/suminv']=(d.nclk+0.3)/(d.sum_inv+1)
feats='nshow nclk nshow_r1 nclk_r1 age_clk age_show skip_after lost_to last_out sum_inv rrank u_nev u_ncl u_nitems nclk_pre nshow_pre'.split()
# learned P(win|on slate): train on half h, predict other half
d['gbm']=np.nan; d['gbm_all']=np.nan
for h in [0,1]:
    for name,mask in [('gbm',d.nclk>0),('gbm_all',d.nclk>=0)]:
        tr=d[(d.half==h)&d.on_slate&mask]; te=(d.half!=h)&mask
        m=lgb.train(dict(objective='binary',learning_rate=0.03,num_leaves=15,min_data_in_leaf=100,bagging_fraction=0.8,bagging_freq=1,feature_fraction=0.8,verbose=-1),lgb.Dataset(tr[feats],tr.won.astype(int)),300)
        d.loc[te,name]=m.predict(d.loc[te,feats])
        if h==0 and name=='gbm': print('importance',dict(sorted(zip(feats,m.feature_importance('gain').round(0)),key=lambda x:-x[1])))
R['gbm_clicked_only']=d.gbm
def evalrule(score,elig,dd=d):
    s=score.where(elig,-np.inf)
    idx=s.groupby(dd.rowid).idxmax()
    p=dd.loc[idx]; p=p[np.isfinite(s.loc[idx].values)]
    return p
base_rows=set(d[d.nclk>0].rowid.unique())
print('T day',Td,'clicked test rows',d.rowid.nunique() ,'with valid past click',len(base_rows))
def boot(p,q=None,B=300):
    # user bootstrap of LB score (wins / rows) and on-slate score; diff vs q
    g=p.groupby('user').agg(w=('won','sum'),n=('won','size'),os=('on_slate','sum'))
    if q is not None:
        g2=q.groupby('user').agg(w2=('won','sum'),n2=('won','size'),os2=('on_slate','sum')); g=g.join(g2,how='outer').fillna(0)
    a=g.values; n=len(a); out=[]
    for b in range(B):
        x=a[rng.integers(0,n,n)].sum(0)
        if q is None: out.append((x[0]/x[1],x[0]/x[2]))
        else: out.append((x[0]/x[1]-x[3]/x[4], x[0]/x[2]-x[3]/x[5]))
    return np.std(out,0)*100
res=[]; picks={}
elig=d.nclk>0
for k,v in R.items():
    p=evalrule(v,elig); picks[k]=p
pall=evalrule(d.gbm_all,d.nclk>=0); picks['gbm_any_shown_item']=pall[pall.rowid.isin(base_rows)]
b=picks['recent']
for k,p in picks.items():
    se=boot(p,b) if k!='recent' else boot(p)
    res.append((k,len(p),p.on_slate.mean()*100,p.won.sum()/p.on_slate.sum()*100,p.won.mean()*100,p.won.mean()*100-b.won.mean()*100,se[0],(p.item.values==b.set_index('rowid').loc[p.rowid].item.values).mean()*100))
print(pd.DataFrame(res,columns='rule n onslate% onslate_score LB dLB_vs_recent se same_as_recent%'.split()).round(2).to_string())
# oracle upper bounds
c=d[d.on_slate]
print('ceiling: any past-click wins',d[elig].groupby('rowid').won.max().mean()*100)
pd.to_pickle({k:p[['rowid','user','item','on_slate','won','half']] for k,p in picks.items()},f'picks_T{Td}.pkl')
d.to_pickle(f'd_T{Td}.pkl')
