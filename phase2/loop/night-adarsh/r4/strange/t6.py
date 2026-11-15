import numpy as np, pandas as pd, sys
sys.path.insert(0,'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
pd.set_option('display.width',250)
from replay import R, metrics, scores
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
u=pd.factorize(R.user)[0]; nu=u.max()+1; h=R.half.values; ck=R.clicked.values
def boot(d,den,B=300):
    g=np.bincount(u,weights=d,minlength=nu); rng=np.random.default_rng(0)
    return np.std([g[rng.integers(0,nu,nu)].sum()/den for _ in range(B)])*100
print('== C: official difference split into clicked rows (checkable) and no-click rows (model only); points on the 75,000-row scale')
for a,b in [('p_r3','p_r2ad'),('p_r3','p_nu'),('p_nu','p_m2'),('p_e36','p_r3'),('p_r3_alt','p_r3'),('p_e36_alt','p_r3')]:
    wa,qa=scores(R[a].values); wb,qb=scores(R[b].values); d=qa-qb; n=len(R)
    dc=np.where(ck,d,0); dn=np.where(~ck,d,0); dr=np.where(ck,wa-wb,0)
    print(f'{a} vs {b}: total {d.sum()/n*100:+.2f} = clicked {dc.sum()/n*100:+.2f} ({boot(dc,n):.2f}) + no-click {dn.sum()/n*100:+.2f} ({boot(dn,n):.2f}); realised on same scale {dr.sum()/n*100:+.2f} ({boot(dr,n):.2f}); no-click halves {dn[h==0].sum()/(h==0).sum()*100:+.2f}/{dn[h==1].sum()/(h==1).sum()*100:+.2f}')
w3,q3=scores(R.p_r3.values); wa,qa=scores(R.p_r2ad.values)
print('share of official total from no-click rows (p_r3):', (q3[~ck].sum()/q3.sum()).round(3), '| rows no-click', (~ck).mean().round(3), '| from 1-item slates', (q3[R.n_slate.values==1].sum()/q3.sum()).round(3))
print('== F: one-item slates. picks that leave the single item')
one=R.n_slate.values==1
for k in ['p_r3','p_e36','p_r3_alt','p_e36_alt']:
    lv=one&np.array([p not in s for p,s in zip(R[k],R.slate)]); print(k,'rows leaving a 1-item slate',int(lv.sum()),'= replay cost',round(lv.sum()/len(R)*100,3),'pts')
e=(R.p_e36!=R.p_r3).values; off=np.array([p not in s for p,s in zip(R.p_e36,R.slate)])
print('e36 switched rows',int(e.sum()),'off-slate (scored 0 in replay)',int((e&off).sum()),'mean q of the r3 pick there',q3[e&off].mean().round(3))
print('== E: lone-deviator bound. rows where p_r3 != our submitted pick; if our submitted pick was ours alone, true q = q/(1-q_sub)')
dif=(R.p_r3!=R.p_r2ad).values; up=np.where(dif&(qa<0.999),q3/np.clip(1-qa,1e-3,None)-q3,0)
print('upper bound on under-credit of p_r3 (all such rows alone):',round(up.sum()/len(R)*100,2),'pts; by seg',(pd.Series(up).groupby(R.seg.values).sum()/len(R)*100).round(2).to_dict(),'| mean q of submitted pick on those rows',qa[dif].mean().round(3))
print('== D: portfolio / concentration of loss by user (warm users); loss = hindsight constant item - ours')
C=pd.read_pickle(H+'ceil_r2.pkl').set_index('rowid').reindex(R.rowid)
warm=R.seg.str.startswith('warm').values; loss=np.where(warm,C.qfu.values-q3,0)
g=pd.DataFrame({'u':u,'loss':loss,'w':warm,'q':q3,'f':C.qfu.values}).query('w').groupby('u').agg(loss=('loss','sum'),n=('loss','size'),q=('q','mean'),f=('f','mean'))
s=g.loss.sort_values(ascending=False); tot=s.sum()
print('warm users',len(g),'| users with zero loss (our constant pick = hindsight best)',(g.loss.abs()<1e-9).mean().round(3),'| top 10% of users carry',(s.head(len(s)//10).sum()/tot).round(3),'of loss; top 20%',(s.head(len(s)//5).sum()/tot).round(3))
print('per-user mean q of our pick: share of users <0.2:',(g.q<0.2).mean().round(3),' >0.8:',(g.q>0.8).mean().round(3),'| those <0.2: mean hindsight q',g.f[g.q<0.2].mean().round(3),'rows share',(g.n[g.q<0.2].sum()/g.n.sum()).round(3))
# picks per user: how many distinct items does p_r3 use per warm user
nd=pd.DataFrame({'u':u[warm],'p':R.p_r3.values[warm]}).groupby('u').p.nunique(); print('distinct p_r3 items per warm user: 1 item',(nd==1).mean().round(3),'2',(nd==2).mean().round(3),'3+',(nd>=3).mean().round(3))
# catalogue churn r1 -> r2
c1=pd.read_parquet('C:/ta/data/r1in/catalog.parquet'); c2=pd.read_parquet('C:/ta/data/r2in/catalog.parquet')
print('== B: catalogue. r1 items',len(c1),'r2 items',len(c2),'r1 items still in r2 catalogue',c1.itemID.isin(c2.itemID).mean().round(3),'| r2 valid_to max - window end',int(c2.valid_to.max()-1737244800),'| r2 valid_from min - window start',int(c2.valid_from.min()-1736812800))
