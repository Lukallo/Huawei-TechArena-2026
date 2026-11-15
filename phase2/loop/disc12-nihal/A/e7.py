import pandas as pd,numpy as np
pd.set_option('display.width',250)
f=pd.read_parquet('feat.parquet'); t0=f.timestamp.min(); f['day']=((f.timestamp-t0)//86400).astype(int); ni=f.i.max()+1
trf=f[(f.pcn==0)&(f.day==0)]; base=trf.groupby('uidx').clicked.mean()
ia=trf.assign(exp=trf.uidx.map(base)).groupby('i').agg(c=('clicked','sum'),e=('exp','sum'))
app=((ia.c+10)/(ia.e+10)).reindex(range(ni)).fillna(1).to_numpy()
g=f[f.day>=1].copy(); g['lapp']=np.log(app[g.i.to_numpy()]); g['lucl']=np.log1p(g.ucl); g['c']=1.0
fr=g[g.pcn==0]; X=fr[['c','lapp','lucl']].to_numpy(); y=fr.clicked.to_numpy(float); b=np.zeros(3)
for _ in range(30):
    p=1/(1+np.exp(-X@b)); b=b+np.linalg.solve((X*(p*(1-p))[:,None]).T@X,X.T@(y-p))
print('fresh model coef',b.round(3))
ck=f[f.clicked==1][['u','i','timestamp','uidx']].rename(columns={'timestamp':'tc','uidx':'cu'})
pc=g[g.pcn>0].copy(); pc['tc']=(pc.timestamp-pc.pc_dt).astype('int64'); pc=pc.merge(ck,on=['u','i','tc']).drop_duplicates(['e','i'])
pc['exp']=1/(1+np.exp(-pc[['c','lapp','lucl']].to_numpy()@b))
def tab(key,nm):
    t=pc.groupby(key,observed=True).agg(clicks=('clicked','sum'),n=('clicked','size'),exp=('exp','sum'))
    t['mult']=t.clicks/t.exp; t['se']=np.sqrt(t.clicks.clip(lower=1))/t.exp; print(nm);print(t.round(2))
pc['age']=pd.cut(pc.pc_dt/3600,[0,6,12,24,36,48,60,72],right=False); pc['early']=pc.cu<5; pc['burnt']=pc.sh_since>0
pc['appq']=pd.qcut(pc.lapp,3,labels=['lo','mid','hi']); pc['uclq']=pd.cut(pc.ucl,[0,4,7,11,200],right=False)
tab('age','multiplier of past click vs fresh expectation, by age'); tab(['early','age'],'by early-click x age'); tab('burnt','burnt'); tab('appq','by item appeal tercile'); tab('uclq','by user click count'); tab('pc_rank','rank')
top=pd.Series(app).rank(ascending=False)
d2=f[(f.day==2)&(f.pcn==0)]; trf=f[(f.pcn==0)&(f.day<2)]; base=trf.groupby('uidx').clicked.mean()
ia=trf.assign(exp=trf.uidx.map(base)).groupby('i').agg(c=('clicked','sum'),e=('exp','sum')); a2=((ia.c+50)/(ia.e+50)).reindex(range(ni)).fillna(1); r=a2.rank(ascending=False)
bm=d2.clicked.mean()
for K in (1,5,20,50):
    x=d2[d2.i.map(r)<=K]; print('top',K,'lift items day2: ctr',round(x.clicked.mean(),4),'n',len(x),'mult vs fresh mean',round(x.clicked.mean()/bm,2),'se',round(np.sqrt(x.clicked.sum())/len(x)/bm,2))
