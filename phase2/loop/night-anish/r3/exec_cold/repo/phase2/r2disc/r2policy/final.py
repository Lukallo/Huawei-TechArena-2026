import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',280)
rng=np.random.default_rng(5)
for Td in [2.0,3.0,4.0]:
    d=pd.read_pickle(f'd_T{Td}.pkl')
    R={'recent':-d.age_clk,'freq(tie recent)':d.nclk-d.age_clk/100,'freq(tie lost,recent)':d.nclk-d.lost_to/100-d.age_clk/1e4,
       'freq-.15lost':d.nclk-0.15*d.lost_to-d.age_clk/100,'freq-.3lost':d.nclk-0.3*d.lost_to-d.age_clk/100,
       'freq-.1age':d.nclk-0.1*d.age_clk,'freq-.3age':d.nclk-0.3*d.age_clk,'freq+.5recent1':d.nclk+0.5*(d.rrank==0)-d.age_clk/100,'freq+1recent1(tie->recent wins by 1)':d.nclk+1.0*(d.rrank==0)-d.age_clk/100,
       'pre+1.5r1':d.nclk_pre+1.5*d.nclk_r1-d.age_clk/100,'1.5pre+r1':1.5*d.nclk_pre+d.nclk_r1-d.age_clk/100}
    elig=d.nclk>0; P={}
    for k,v in R.items():
        s=v.where(elig,-np.inf); P[k]=d.loc[s.groupby(d.rowid).idxmax()].set_index('rowid')[['user','item','on_slate','won','half','ehat']]
    out=[]
    for k,x in P.items():
        x=x.assign(est=np.where(x.on_slate,x.won.astype(float),x.ehat)); bb=P['freq(tie recent)'].loc[x.index]; be=np.where(bb.on_slate,bb.won.astype(float),bb.ehat)
        df=pd.DataFrame({'u':x.user,'d':x.est-be,'l':x.won.astype(float)-bb.won.astype(float)}); gs=df.groupby('u').agg(s=('d','sum'),l=('l','sum'),n=('d','size')).values
        bs=np.array([(lambda s:(s[0]/s[2],s[1]/s[2]))(gs[rng.integers(0,len(gs),len(gs))].sum(0)) for _ in range(300)])
        both=x.on_slate&bb.on_slate&(x.item!=bb.item)
        out.append(dict(rule=k,onslate=x.on_slate.mean()*100,os_score=x.won.sum()/x.on_slate.sum()*100,LB=x.won.mean()*100,EST=x.est.mean()*100,dLB=df.l.mean()*100,seLB=bs[:,1].std()*100,dEST=df.d.mean()*100,seEST=bs[:,0].std()*100,h2h=(x.won[both].mean()-bb.won[both].mean())*100,n=both.sum(),LB_h0=x.won[x.half==0].mean()*100,LB_h1=x.won[x.half==1].mean()*100))
    print('T',Td,'n rows',len(x)); print(pd.DataFrame(out).round(2).to_string())
