import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',300)
def load(Td):
    d=pd.read_pickle(f'c_T{Td}.pkl').reset_index(drop=True)
    d['nclk_pre']=d.nclk-d.nclk_r1; d['nshow_pre']=d.nshow-d.nshow_r1
    d['r1rate']=d.nshow_r1/d.u_nr1.clip(lower=1)                 # share of user's R1 pooled slates carrying the item
    d['rival_r1']=(d.nshow_r1-d.ours_r1)/d.u_nr1.clip(lower=1)   # same, excluding slates where WE offered it
    d['g_wr']=(d.g_clk_r1+1)/(d.g_show_r1c+3)                    # item global R1 win share when on a clicked slate
    d['g_pop']=np.log1p(d.g_clk_pre+d.g_clk_r1)
    d['share']=d.nclk/d.u_ncl
    d['base']=d.nclk-d.age_clk/100
    return d
def pick(d,score):
    return d.loc[score.groupby(d.rowid).idxmax()].set_index('rowid')
def table(d,R,base='shipped',B=300,seed=0):
    rng=np.random.default_rng(seed); P={k:pick(d,v) for k,v in R.items()}; bb=P[base]; out=[]
    for k,x in P.items():
        df=pd.DataFrame({'u':x.user.values,'l':x.won.values.astype(float)-bb.won.values.astype(float),'o':x.on_slate.values.astype(float)-bb.on_slate.values})
        gs=df.groupby('u').agg(l=('l','sum'),n=('l','size')).values
        bs=np.array([(lambda s:s[0]/s[1])(gs[rng.integers(0,len(gs),len(gs))].sum(0)) for _ in range(B)])
        both=(x.on_slate&bb.on_slate&(x.item!=bb.item)).values
        out.append(dict(rule=k,differ=(x.item!=bb.item).mean()*100,onslate=x.on_slate.mean()*100,os_score=x.won.sum()/x.on_slate.sum()*100,LB=x.won.mean()*100,dLB=df.l.mean()*100,se=bs.std()*100,
            h2h_new=x.won[both].mean()*100,h2h_base=bb.won[both].mean()*100,n_h2h=both.sum(),dLB_h0=df.l[(x.half==0).values].mean()*100,dLB_h1=df.l[(x.half==1).values].mean()*100))
    return pd.DataFrame(out).round(2)
