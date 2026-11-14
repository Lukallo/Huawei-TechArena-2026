from lib import *
class LR:
    def fit(self,X,y,lam=1.0):
        X=np.asarray(X,float); self.mu=X.mean(0); self.sd=X.std(0)+1e-9; Z=np.c_[np.ones(len(X)),(X-self.mu)/self.sd]; w=np.zeros(Z.shape[1]); y=np.asarray(y,float)
        for _ in range(30):
            p=1/(1+np.exp(-Z@w)); W=p*(1-p)+1e-9; H=Z.T@(Z*W[:,None])+lam*np.eye(len(w)); w=w+np.linalg.solve(H,Z.T@(y-p)-lam*w)
        self.w=w; self.coef_=w[1:]; return self
    def predict(self,X): return 1/(1+np.exp(-(np.c_[np.ones(len(X)),(np.asarray(X,float)-self.mu)/self.sd]@self.w)))
D={T:load(T) for T in [2.0,3.0,4.0]}
def feats(d):
    X=pd.DataFrame({'nclk':d.nclk.clip(upper=10),'lnclk':np.log1p(d.nclk),'share':d.share,'l3':d.l3,'l5':d.l5,'l10':d.l10,'streak':d.streak.clip(upper=5),'top_rec':(d.rrank==0)*1.,'rr1':(d.rrank==1)*1.,
      'lastev':d.lastev_clk,'llost':np.log1p(d.lost_to),'lskip':np.log1p(d.skip_after),'age':np.minimum(d.age_clk,8),'todn':d.todn.clip(upper=4),'todshare':d.todn/d.nclk,
      'nclk_r1':d.nclk_r1.clip(upper=8),'ctr':(d.nclk+0.5)/(d.nshow+2),'g_wr':d.g_wr,'g_pop':d.g_pop,'avg_sz':d.avg_sz_won,'r1rate':d.r1rate,
      'rel':d.nclk/d.groupby('rowid').nclk.transform('max'),'ncand':np.log(d.groupby('rowid').nclk.transform('size')),'lncl':np.log1p(d.u_ncl)})
    return X
F={T:feats(D[T]) for T in D}
SETS={'pref':['nclk','lnclk','share','l3','l5','l10','streak','top_rec','rr1','lastev','llost','lskip','age','todn','todshare','nclk_r1','ctr','rel','ncand','lncl','avg_sz'],
      'pref+item':None,'pref+item+r1rate':None,
      'tiny':['lnclk','share','l5','streak','llost','rel']}
SETS['pref+item']=SETS['pref']+['g_wr','g_pop']; SETS['pref+item+r1rate']=SETS['pref+item']+['r1rate']
def fit(T,h,cols):
    d=D[T]; m=(d.on_slate&(d.half==h)).values
    return LR().fit(F[T].loc[m,cols],d.won[m].astype(int))
for Ttr,Tte in [(2.0,4.0),(3.0,4.0),(4.0,2.0)]:
    d=D[Tte]; R={'shipped':d.base}
    for name,cols in SETS.items():
        s=pd.Series(np.nan,index=d.index)
        for h in [0,1]:
            mdl=fit(Ttr,h,cols); te=(d.half!=h).values; s[te]=mdl.predict(F[Tte].loc[te,cols])
        R['LR '+name]=s
        # hedged: P(win|on) x on-slate proxy (persistent in history)
        R['LR '+name+' x persist']=s*np.where(d.r1rate>0.75,1,0.15)
        if name=='tiny': print('tiny coefs (std units)',dict(zip(cols,mdl.coef_.round(2))))
    R['l5,nclk,recent']=d.l5*100+d.nclk-d.age_clk/100
    R['nclk+l5']=d.nclk+d.l5-d.age_clk/100
    R['nclk+streak']=d.nclk+d.streak-d.age_clk/100
    R['nclk+.5streak']=d.nclk+.5*d.streak-d.age_clk/100
    R['nclk+todn']=d.nclk+0.5*d.todn-d.age_clk/100
    R['nclk-.15lost']=d.nclk-.15*d.lost_to-d.age_clk/100
    R['nclk tie->fewest lost']=d.nclk-d.lost_to/100-d.age_clk/1e4
    R['nclk tie->g_wr']=d.nclk+d.g_wr/10
    R['nclk (persist only if any)']=d.base+np.where(d.r1rate>0.75,1000,0)
    R['nclk_r1 then nclk']=d.nclk_r1*100+d.base
    print(f'==== train T={Ttr} (cross-half) -> test T={Tte}, warm clicked rows {d.rowid.nunique()}'); print(table(d,R).to_string())
