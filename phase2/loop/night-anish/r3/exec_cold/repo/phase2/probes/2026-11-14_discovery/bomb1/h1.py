# H1: item appeal estimated by MNL-with-outside-option + user-rank fatigue vs smoothed CTR. Time split 80/20.
import pandas as pd, numpy as np, json
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')])
ev=ev.sort_values(['timestamp','event_id']).reset_index(drop=True)
ev['rk']=ev.groupby('user_id').cumcount(); ev['clk']=ev.clicked_item.notna()
items=sorted({i for d in ev.displayed_items for i in d}); ix={k:j for j,k in enumerate(items)}; NI=len(items)
N=len(ev); S=np.full((N,3),NI); 
for r,d in enumerate(ev.displayed_items):
    for c,i in enumerate(d): S[r,c]=ix[i]
y=np.array([ (d.index(c) if isinstance(c,str) else 3) for d,c in zip(ev.displayed_items,ev.clicked_item)])
rk=ev.rk.values; cut=int(N*0.8); tr=np.arange(N)<cut
te=(~tr)&(y<3)&((S<NI).sum(1)==3); print('test events',te.sum())
uid=ev.user_id.values
rng=np.random.default_rng(0)
def acc_vec(score, noise=None):  # score: array NI+1 (item-level) or N x3
    sc=score[S[te]] if score.ndim==1 else score[te]
    sc=sc+1e-9*rng.random(sc.shape)
    return (sc.argmax(1)==y[te]).astype(float)
def boot(v, w=None):
    df=pd.DataFrame({'u':uid[te],'v':v}); g=df.groupby('u').v.agg(['sum','size']); 
    bs=[]; 
    for _ in range(1000):
        k=rng.integers(0,len(g),len(g)); bs.append(g['sum'].values[k].sum()/g['size'].values[k].sum())
    return v.mean(), np.std(bs)
# baseline smoothed CTR
imp=np.bincount(S[tr].ravel(),minlength=NI+1).astype(float); 
cl=np.bincount(S[tr][y[tr]<3, :][np.arange((y[tr]<3).sum()), y[tr][y[tr]<3]],minlength=NI+1).astype(float)
p0=cl.sum()/imp[:NI].sum()
res={}
for k in [5,10,20,50]:
    res[f'ctr_k{k}']=acc_vec((cl+k*p0)/(imp+k))
res['clicks']=acc_vec(cl); 
# fatigue-adjusted CTR: expected clicks by rank
rate=pd.Series((y[tr]<3)).groupby(rk[tr]).mean(); rr=rate.reindex(range(20)).interpolate().ffill().values/ (y[tr]<3).mean()
ex=np.zeros(NI+1); np.add.at(ex, S[tr].ravel(), np.repeat(rr[rk[tr]],3))
for k in [10,20]: res[f'fatadj_ctr_k{k}']=acc_vec((cl+k*p0)/(ex+k))
# recent-only CTR (last 24h of train)
tcut=ev.timestamp.values[cut]; rec=tr&(ev.timestamp.values>tcut-86400)
imr=np.bincount(S[rec].ravel(),minlength=NI+1).astype(float); yr=y[rec]; clr=np.bincount(S[rec][yr<3][np.arange((yr<3).sum()),yr[yr<3]],minlength=NI+1).astype(float)
res['ctr_last24h_k10']=acc_vec((clr+10*clr.sum()/imr[:NI].sum())/(imr+10))
# MNL with outside option
from scipy.optimize import minimize
St=S[tr]; yt=y[tr]; rt=rk[tr]; nt=len(yt)
def fit(lam, fat=True, cond=False, epochs=300):
    def f(th):
        a=th[:NI+1]; b=th[NI+1:]
        u=a[St].copy(); u[St==NI]=-1e9
        o=(b[rt] if fat else np.full(nt,b[0]))
        U=np.concatenate([u,o[:,None]],1)
        if cond: U[:,3]=-1e9; w=(yt<3).astype(float)
        else: w=np.ones(nt)
        U-=U.max(1,keepdims=True); P=np.exp(U); P/=P.sum(1,keepdims=True)
        nll=-(w*np.log(P[np.arange(nt),yt]+1e-300)).sum()
        G=P*w[:,None]; G[np.arange(nt),yt]-=w
        ga=np.zeros(NI+1); np.add.at(ga,St.ravel(),G[:,:3].ravel()); ga[NI]=0
        gb=np.zeros(20)
        if fat: np.add.at(gb,rt,G[:,3])
        else: gb[0]=G[:,3].sum()
        ga[:NI]+=2*lam*a[:NI]
        return nll+lam*(a[:NI]**2).sum(), np.concatenate([ga,gb])
    r=minimize(f,np.zeros(NI+21),jac=True,method='L-BFGS-B',options={'maxiter':epochs})
    return r.x[:NI+1], r.x[NI+1:]
for lam in [0.5,1,2,4]:
    a,b=fit(lam); res[f'mnl_fat_lam{lam}']=acc_vec(a)
    if lam==1: print('outside-option by rank',np.round(b,2)); A=a
a,_=fit(1,fat=False); res['mnl_nofat_lam1']=acc_vec(a)
a,_=fit(1,cond=True); res['condlogit_lam1']=acc_vec(a)
res['shuffled_mnl']=acc_vec(np.append(rng.permutation(A[:NI]),0))
base=res['ctr_k10']
for k,v in res.items():
    m,se=boot(v); dm,dse=boot(v-base); print(f'{k:20s} acc {m:.4f} +-{se:.4f}   delta vs ctr_k10 {dm:+.4f} +-{dse:.4f}')
# acc of ctr_k10 by user rank and by day-part
v=res['mnl_fat_lam1']; print(pd.DataFrame({'rk':pd.cut(rk[te],[-1,11,13,15,17,19]),'ctr':base,'mnl':v}).groupby('rk').agg(['mean','size']))
np.save('a_mnl.npy',A)
