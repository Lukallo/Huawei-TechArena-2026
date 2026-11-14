import pandas as pd, numpy as np, sys, lightgbm as lgb
pd.set_option('display.width',250)
Td=float(sys.argv[1]) if len(sys.argv)>1 else 2.0
d=pd.read_pickle(f'd_T{Td}.pkl'); rng=np.random.default_rng(1)
d['nonclk']=d.nshow-d.nclk; d['noclk_ev']=d.nshow-d.nclk-d.lost_to  # shown, nobody clicked
d['nonclk_r1']=d.nshow_r1-d.nclk_r1; d['nonclk_pre']=d.nonclk-d.nonclk_r1
d['recent1']=(d.rrank==0).astype(int)
# logistic regression via numpy (IRLS) on on-slate clicked candidates, half 0 -> apply all; report coefs both halves
def logit(X,y,it=30):
    X=np.c_[np.ones(len(X)),X]; w=np.zeros(X.shape[1])
    for _ in range(it):
        p=1/(1+np.exp(-X@w)); W=p*(1-p)+1e-9
        w+=np.linalg.solve(X.T@(X*W[:,None])+1e-6*np.eye(X.shape[1]),X.T@(y-p))
    return w
F=['nclk_pre','nclk_r1','lost_to','noclk_ev','recent1','age_clk']
F2=['nclk_pre','nclk_r1','nonclk_pre','nonclk_r1','recent1']
for name,ff in [('lin',F),('lin2',F2)]:
    d[name]=np.nan
    for h in [0,1]:
        tr=d[(d.half==h)&d.on_slate&(d.nclk>0)]
        w=logit(tr[ff].values.astype(float),tr.won.values.astype(float))
        print(name,'half',h,dict(zip(['b0']+ff,w.round(3))))
        m=d.half!=h; d.loc[m,name]=d.loc[m,ff].values.astype(float)@w[1:]
R={'recent':-d.age_clk,'freq':d.nclk-d.age_clk/100,'w_r1x2':d.nclk_pre+2*d.nclk_r1-d.age_clk/100,'gbm':d.gbm,'lin':d.lin,'lin2':d.lin2,
   'freq-.3lost':d.nclk-0.3*d.lost_to-d.age_clk/100,'freq-.5lost':d.nclk-0.5*d.lost_to-d.age_clk/100,'freq-.75lost':d.nclk-0.75*d.lost_to-d.age_clk/100,'freq-1lost':d.nclk-1.0*d.lost_to-d.age_clk/100,
   'w2-.5lost':d.nclk_pre+2*d.nclk_r1-0.5*d.lost_to-d.age_clk/100,'w2-1lost':d.nclk_pre+2*d.nclk_r1-1.0*d.lost_to-d.age_clk/100,
   'freq-.5lost-.1noclk':d.nclk-0.5*d.lost_to-0.1*d.noclk_ev-d.age_clk/100}
elig=d.nclk>0; P={}
for k,v in R.items():
    s=v.where(elig,-np.inf); P[k]=d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')[['user','item','on_slate','won','half']]
def h2h(a,b,B=300):
    x=P[a].join(P[b],rsuffix='_b'); n=len(x)
    both=x[(x.item!=x.item_b)&x.on_slate&x.on_slate_b]
    g=both.groupby('user').agg(w=('won','sum'),wb=('won_b','sum'),n=('won','size')).values
    bs=[ (lambda s:(s[0]-s[1])/s[2])(g[rng.integers(0,len(g),len(g))].sum(0)) for _ in range(B)]
    # all rows LB diff
    return dict(rule=a,vs=b,differ=round((x.item!=x.item_b).mean()*100,1),both_on=len(both),a_win=round(both.won.mean()*100,1),b_win=round(both.won_b.mean()*100,1),d=round((both.won.mean()-both.won_b.mean())*100,1),se=round(np.std(bs)*100,1),
      onslate=round(x.on_slate.mean()*100,1),os_score=round(x.won.sum()/x.on_slate.sum()*100,2),LB=round(x.won.mean()*100,2))
for base in ['recent','freq']:
    print(pd.DataFrame([h2h(k,base) for k in R if k!=base]).to_string())
pd.to_pickle(P,f'P_T{Td}.pkl'); d.to_pickle(f'd_T{Td}.pkl')
