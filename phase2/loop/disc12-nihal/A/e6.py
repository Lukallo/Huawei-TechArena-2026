import pandas as pd,numpy as np,hashlib
import lg as sm
pd.set_option('display.width',250)
f=pd.read_parquet('feat.parquet'); t0=f.timestamp.min(); f['day']=((f.timestamp-t0)//86400).astype(int); ni=f.i.max()+1
def appeal(tr):
    trf=tr[tr.pcn==0]; base=trf.groupby('uidx').clicked.mean()
    ia=trf.assign(exp=trf.uidx.map(base)).groupby('i').agg(c=('clicked','sum'),e=('exp','sum'))
    return ((ia.c+10)/(ia.e+10)).reindex(range(ni)).fillna(1).to_numpy()
# --- D: composition. mechanism test: appeal from days1-2, test rows = day0 uidx<5 (high click regime) ; and appeal d0-1 -> day 2
for nm,app,te in [('early regime (uidx<5, day0; appeal from d1-2)',appeal(f[f.day>=1]),f[(f.day==0)&(f.uidx<5)]),('late regime (day2; appeal from d0-1)',appeal(f[f.day<2]),f[f.day==2])]:
    te=te.assign(app=app[te.i.to_numpy()]); te=te[te.groupby('e').pos.transform('size')==3]
    te['oth']=te.groupby('e').app.transform('sum')-te.app
    te['othpc']=te.groupby('e').pcn.transform(lambda x:(x>0).sum())-(te.pcn>0)
    g=te[te.pcn==0]
    print('---',nm,len(g)); print(g.groupby(pd.qcut(g.oth,5),observed=True).agg(ctr=('clicked','mean'),n=('clicked','size'),ownapp=('app','mean')).round(4))
    X=pd.DataFrame({'lapp':np.log(g.app),'oth':g.oth-2,'uidx':np.log1p(g.uidx),'lucl':np.log1p(g.ucl)})
    print(sm.Logit(g.clicked,sm.add_constant(X)).fit().summary().tables[1])
    print('fresh CTR when slate has another past-click item:',g.groupby('othpc').clicked.agg(['mean','size','sum']))
    # slate-level: P(any click) vs independent prediction
# slate click prob vs independence at uidx 0
e0=f[(f.uidx==0)]; p=e0.clicked.mean(); print('uidx0 item ctr',p,'slate click rate',e0.groupby('e').clicked.sum().mean(),'indep any-click',1-(1-p)**3, 'max clicks/slate',e0.groupby('e').clicked.sum().max())
# --- warm alternative choices, day 2 (fit day<2) and day1 (fit day0)
ck=f[f.clicked==1][['u','i','timestamp','uidx']].rename(columns={'timestamp':'tc','uidx':'c_uidx'})
um=pd.read_parquet('umap.parquet').set_index('u').user_id
half=um.map(lambda s:int(hashlib.md5(s.encode()).hexdigest(),16)%2)
rng=np.random.default_rng(1)
for TD in (2,1):
    app=appeal(f[f.day<TD])
    # user's past clicks before test day (static per user at day start; ignore within-test-day clicks for the alt policy -> compare both policies on same static basis)
    pcs=f[(f.day<TD)&(f.clicked==1)].groupby(['u','i']).agg(tc=('timestamp','max'),cu=('uidx','max'),n=('clicked','size')).reset_index()
    burnt=f[(f.day<TD)&(f.clicked==0)&(f.pcn>0)][['u','i']].drop_duplicates().assign(b=1)
    pcs=pcs.merge(burnt,how='left').fillna({'b':0}); pcs['app']=app[pcs.i.to_numpy()]
    pcs['r_recent']=pcs.groupby('u').tc.rank(ascending=False,method='first')
    pcs['r_app']=pcs.groupby('u').app.rank(ascending=False,method='first')
    pcs['sc']=pcs.app*np.where(pcs.cu<5,0.6,1.0)*np.exp(-(( t0+TD*86400-pcs.tc)/86400)*0.3)*np.where(pcs.b>0,0.2,1)
    pcs['r_model']=pcs.groupby('u').sc.rank(ascending=False,method='first')
    pcs['r_rand']=pcs.assign(z=rng.random(len(pcs))).groupby('u').z.rank(ascending=False,method='first')
    te=f[f.day==TD].merge(pcs,on=['u','i'])
    te=te[te.pcn==te.n]  # not re-clicked yet within the test day (static state)
    print(f'=== warm picks, test day {TD}: reshown static past clicks n={len(te)} ctr={te.clicked.mean():.4f}')
    def stat(m):
        g=te[m]; a=g.groupby('u').clicked.agg(['sum','size']); return a
    ref=stat(te.r_recent==1)
    for nm in ['r_recent','r_app','r_model','r_rand']:
        a=stat(te[nm]==1); us=sorted(set(a.index)|set(ref.index)); A=a.reindex(us).fillna(0).to_numpy(); R=ref.reindex(us).fillna(0).to_numpy()
        idx=rng.integers(0,len(us),(500,len(us))); va=A[idx].sum(1); vr=R[idx].sum(1); d=va[:,0]/va[:,1]-vr[:,0]/vr[:,1]
        h=half.reindex(us).to_numpy(); hv=[A[h==k,0].sum()/A[h==k,1].sum()-R[h==k,0].sum()/R[h==k,1].sum() for k in (0,1)]
        print(f'{nm:9s} CTR-when-shown {100*A[:,0].sum()/A[:,1].sum():.2f}% n={int(A[:,1].sum())} diff vs recent {100*(A[:,0].sum()/A[:,1].sum()-R[:,0].sum()/R[:,1].sum()):+.2f} (SE {100*d.std():.2f}) halves {100*hv[0]:+.2f}/{100*hv[1]:+.2f}  agree_with_recent {((te[nm]==1)&(te.r_recent==1)).sum()/(te[nm]==1).sum():.2f}')
    X=pd.DataFrame({'lapp':np.log(te.app),'age_d':(te.timestamp-te.tc)/86400,'early_click':(te.cu<5)*1.,'burnt':te.b,'lucl':np.log1p(te.ucl)})
    print(sm.Logit(te.clicked,sm.add_constant(X)).fit().summary().tables[1])
