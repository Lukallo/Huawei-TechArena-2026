import pandas as pd, numpy as np, sys, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
for Td in [2.0,3.0]:
    d=pd.read_pickle(f'd_T{Td}.pkl'); P=pd.read_pickle(f'P2_T{Td}.pkl')
    print('==== T',Td)
    f=d.loc[(d.nclk-d.age_clk/100).where(d.nclk>0,-np.inf).groupby(d.rowid).idxmax()].set_index('rowid')
    r=d.loc[(-d.age_clk).where(d.nclk>0,-np.inf).groupby(d.rowid).idxmax()].set_index('rowid')
    x=f.join(r,rsuffix='_r'); x=x[x.nclk>0]
    x['est']=np.where(x.on_slate,x.won,x.ehat); x['est_r']=np.where(x.on_slate_r,x.won_r,x.ehat_r)
    x['dtb']=pd.cut(x.dt,[0,0.5,1,1.5,2,3]);
    print('score by days-into-test (freq, recent): on-slate score, EST'); 
    print(x.groupby('dtb').apply(lambda g:pd.Series(dict(n=len(g),freq_os=g.won.sum()/g.on_slate.sum()*100,rec_os=g.won_r.sum()/g.on_slate_r.sum()*100,freq_est=g.est.mean()*100,rec_est=g.est_r.mean()*100,f_on=g.on_slate.mean()*100))).round(1).to_string())
    x['uclk']=pd.cut(x.u_ncl,[0,1,2,4,6,9,100])
    print(x.groupby('uclk').apply(lambda g:pd.Series(dict(n=len(g),differ=(g.item!=g.item_r).mean()*100,freq_est=g.est.mean()*100,rec_est=g.est_r.mean()*100,freq_LB=g.won.mean()*100,rec_LB=g.won_r.mean()*100))).round(1).to_string())
    x['topn']=x.nclk.clip(upper=6)
    print('by top item click count'); print(x.groupby('topn').apply(lambda g:pd.Series(dict(n=len(g),on=g.on_slate.mean()*100,freq_os=g.won.sum()/g.on_slate.sum()*100,freq_est=g.est.mean()*100,rec_est=g.est_r.mean()*100))).round(1).to_string())
    b=x[(x.item!=x.item_r)&x.on_slate&x.on_slate_r].copy()
    b['margin']=(b.nclk-b.nclk_r).clip(upper=3); b['rec_r1']=(b.nclk_r1_r>0); b['rec_age']=pd.cut(b.age_clk_r,[0,0.25,0.5,1,2,6]); b['fskip']=b.skip_after.clip(upper=3)
    for k in ['margin','rec_age','fskip',['margin','fskip']]:
        print(b.groupby(k).agg(n=('won','size'),freq=('won','mean'),rec=('won_r','mean')).round(3).to_string())
    # ties in freq: which tie-break
    d2=d[d.nclk>0].copy(); mx=d2.groupby('rowid').nclk.transform('max'); t=d2[(d2.nclk==mx)]; t=t[t.groupby('rowid').item.transform('size')>1]
    t=t[t.on_slate]; 
    print('tied-top candidates on slate: win by recency-rank-in-tie / lost_to / mnl rank'); 
    t['rk_rec']=t.groupby('rowid').age_clk.rank(method='first').clip(upper=3); t['rk_lost']=t.groupby('rowid').lost_to.rank(method='min').clip(upper=3); t['rk_mnl']=t.groupby('rowid')['mnl_1.0_4.0'].rank(ascending=False,method='first').clip(upper=3); t['rk_pop']=t.groupby('rowid').pop_ctr.rank(ascending=False,method='first').clip(upper=3);t['rk_gbm']=t.groupby('rowid').gbm.rank(ascending=False,method='first').clip(upper=3)
    t=t[t.groupby('rowid').item.transform('size')>1]
    for k in ['rk_rec','rk_lost','rk_mnl','rk_pop','rk_gbm']: print(k,t.groupby(k).won.agg(['mean','size']).round(3).to_dict('index'))
