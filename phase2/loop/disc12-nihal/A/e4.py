import pandas as pd,numpy as np, scipy.sparse as sp
pd.set_option('display.width',250)
f=pd.read_parquet('feat.parquet'); t0=f.timestamp.min()
f['h']=(f.timestamp-t0)/3600; f['day']=(f.h//24).astype(int)
ck=f[f.clicked==1][['u','i','timestamp','uidx','h']].rename(columns={'timestamp':'tc','uidx':'c_uidx','h':'c_h'})
pc=f[f.pcn>0].copy(); pc['tc']=(pc.timestamp-pc.pc_dt).astype('int64')
pc=pc.merge(ck,on=['u','i','tc'],how='left').drop_duplicates(['e','i'])
print('matched',pc.c_uidx.notna().mean())
# item appeal from fresh rows, day0-1 (train) smoothed, relative to uidx-baseline
tr=f[(f.pcn==0)&(f.day<2)]; base=tr.groupby('uidx').clicked.mean()
tr=tr.assign(exp=tr.uidx.map(base)); ia=tr.groupby('i').agg(c=('clicked','sum'),e=('exp','sum')); ia['app']=(ia.c+5)/(ia.e+5)
pc['app']=pc.i.map(ia.app).fillna(1)
g=pc[pc.day>=1]
print('reclick (day>=1) by click-uidx x pc_dt')
cb=pd.cut(g.c_uidx,[0,5,10,20,34,100],right=False); db=pd.cut(g.pc_dt/3600,[0,6,12,24,36,48,60,72],right=False)
print(g.pivot_table(index=cb,columns=db,values='clicked',aggfunc='mean',observed=True).round(3)); print(g.pivot_table(index=cb,columns=db,values='clicked',aggfunc='size',observed=True))
g2=pc[pc.day==2]
print('day2 reclick by appeal tercile (appeal fit day0-1)'); q=pd.qcut(g2.app,3); print(g2.groupby(q,observed=True).clicked.agg(['mean','size','sum']))
print('day>=1 (appeal partly in-sample)'); q=pd.qcut(g.app,3); print(g.groupby(q,observed=True).clicked.agg(['mean','size']))
# logistic
import lg as sm
X=pd.DataFrame({'ldt':np.log1p(g2.pc_dt/3600),'lapp':np.log(g2.app),'cu':np.log1p(g2.c_uidx.fillna(0)),'ucl':np.log1p(g2.ucl),'sh':(g2.sh_since>0)*1.,'rank1':(g2.pc_rank==1)*1.})
print(sm.Logit(g2.clicked,sm.add_constant(X)).fit(disp=0).summary().tables[1])
# cooc for fresh day-2 rows
trc=f[(f.clicked==1)&(f.day<2)][['u','i']].drop_duplicates()
nu=f.u.max()+1; ni=f.i.max()+1
M=sp.csr_matrix((np.ones(len(trc)),(trc.u,trc.i)),shape=(nu,ni))
Cn=(M.T@M).tocsr(); Cn.setdiag(0); pop=np.asarray(M.sum(0)).ravel()
# user profile score: for each test fresh row (u,i): sum_j in clicks(u) C[j,i] ; expected under independence: sum_j pop_j*pop_i/nu
S=(M@Cn).tocsr()   # u x i
te=f[(f.day==2)&(f.pcn==0)]
s=np.asarray(S[te.u.to_numpy(),te.i.to_numpy()]).ravel()
npj=np.asarray(M@sp.csr_matrix(pop).T.todense()).ravel() if False else np.asarray(M@pop).ravel()
exp=npj[te.u.to_numpy()]*pop[te.i.to_numpy()]/nu
te=te.assign(s=s,exp=exp,app=te.i.map(ia.app).fillna(1),lift=(s+1)/(exp+1))
print('fresh day2: CTR by cooc lift decile'); q=pd.qcut(te.lift.rank(method='first'),10,labels=False); print(te.groupby(q).agg(ctr=('clicked','mean'),n=('clicked','size'),app=('app','mean'),ucl=('ucl','mean'),lift=('lift','mean')).round(4))
# within user-clickiness & appeal control: logistic
X=pd.DataFrame({'lapp':np.log(te.app),'lucl':np.log1p(te.ucl),'llift':np.log(te.lift),'ls':np.log1p(te.s),'lexp':np.log1p(te.exp)})
print(sm.Logit(te.clicked,sm.add_constant(X[['lapp','lucl','llift']])).fit(disp=0).summary().tables[1])
print(sm.Logit(te.clicked,sm.add_constant(X[['lapp','lucl','ls','lexp']])).fit(disp=0).summary().tables[1])
# top-appeal fresh items CTR on day 2 by app rank
r=ia.app.rank(ascending=False); te['ar']=te.i.map(r)
print(te.groupby(pd.cut(te.ar,[0,1,5,20,100,500,2000,8000]),observed=True).clicked.agg(['mean','size','sum']))
