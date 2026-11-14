# H2: fresh-user clicks are item-agnostic noise; estimate item appeal with rank-aware weighting. Time split 80/20 (leak-free).
import pandas as pd, numpy as np, json
from scipy.optimize import minimize
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')]).sort_values(['timestamp','event_id']).reset_index(drop=True)
ev['rk']=ev.groupby('user_id').cumcount()
items=sorted({i for d in ev.displayed_items for i in d}); ix={k:j for j,k in enumerate(items)}; NI=len(items)
N=len(ev); S=np.full((N,3),NI)
for r,d in enumerate(ev.displayed_items):
    for c,i in enumerate(d): S[r,c]=ix[i]
y=np.array([(d.index(c) if isinstance(c,str) else 3) for d,c in zip(ev.displayed_items,ev.clicked_item)])
rk=ev.rk.values; cut=int(N*0.8); tr=np.arange(N)<cut; te=(~tr)&(y<3)&((S<NI).sum(1)==3); uid=ev.user_id.values
print('test clicked slates',te.sum(),'test ranks',np.bincount(rk[te]))
# position by rank; click rate by slate size by rank
pos=pd.DataFrame({'rb':pd.cut(rk[y<3],[-1,1,5,11,19]),'y':y[y<3]}); print(pos.groupby('rb').y.value_counts(normalize=True).unstack().round(3))
nn=(S<NI).sum(1); print(pd.DataFrame({'rb':pd.cut(rk,[-1,1,5,11,19]),'n':nn,'c':y<3}).pivot_table(index='rb',columns='n',values='c',aggfunc='mean').round(3))
rng=np.random.default_rng(0)
def acc(score):
    sc=score[S[te]]+1e-9*rng.random((te.sum(),3)); return (sc.argmax(1)==y[te]).astype(float)
def boot(v):
    g=pd.DataFrame({'u':uid[te],'v':v}).groupby('u').v.agg(['sum','size']); s=g['sum'].values; n=g['size'].values; bs=[]
    for _ in range(1000):
        k=rng.integers(0,len(g),len(g)); bs.append(s[k].sum()/n[k].sum())
    return v.mean(), np.std(bs)
def ctr(mask,k,w=None):
    w=np.ones(N) if w is None else w
    imp=np.zeros(NI+1); np.add.at(imp,S[mask].ravel(),np.repeat(w[mask],3))
    m=mask&(y<3); cl=np.zeros(NI+1); np.add.at(cl,S[m,y[m]],w[m]); p0=cl.sum()/imp[:NI].sum()
    return (cl+k*p0)/(imp+k)
res={'ctr_all_k10':acc(ctr(tr,10)),'ctr_all_k20':acc(ctr(tr,20))}
for R in [2,4,6,8,10]:
    for k in [10,20]: res[f'ctr_rk>={R}_k{k}']=acc(ctr(tr&(rk>=R),k))
# MNL with outside option and rank-dependent scale beta_r (beta fixed 1 at r>=12)
St=S[tr]; yt=y[tr]; rt=rk[tr]; nt=len(yt); NB=13; rbt=np.minimum(rt,NB-1)
def fit(lam,scale=True):
    def f(th):
        a=th[:NI+1]; b=th[NI+1:NI+21]; be=np.append(th[NI+21:],1.0) if scale else np.ones(NB)
        A=a[St]; u=be[rbt][:,None]*A; u[St==NI]=-1e9
        U=np.concatenate([u,b[rt][:,None]],1); U-=U.max(1,keepdims=True); P=np.exp(U); P/=P.sum(1,keepdims=True)
        nll=-np.log(P[np.arange(nt),yt]+1e-300).sum(); G=P.copy(); G[np.arange(nt),yt]-=1
        G3=G[:,:3]*(St<NI)
        ga=np.zeros(NI+1); np.add.at(ga,St.ravel(),(G3*be[rbt][:,None]).ravel()); ga[NI]=0; ga[:NI]+=2*lam*a[:NI]
        gb=np.zeros(20); np.add.at(gb,rt,G[:,3])
        gbe=np.zeros(NB); np.add.at(gbe,rbt,(G3*A).sum(1))
        return nll+lam*(a[:NI]**2).sum(), np.concatenate([ga,gb,gbe[:NB-1] if scale else np.zeros(NB-1)])
    x0=np.zeros(NI+21+NB-1); x0[NI+21:]=1.0
    r=minimize(f,x0,jac=True,method='L-BFGS-B',options={'maxiter':500}); return r.x[:NI+1], np.append(r.x[NI+21:],1.0), r.fun
for lam in [0.25,0.5,1,2]:
    a,be,fv=fit(lam); res[f'mnl_scale_lam{lam}']=acc(a); print('lam',lam,'obj',round(fv,1),'beta by rank',np.round(be,2))
    if lam==0.5: A=a; np.save('a_scale.npy',a)
a,_,fv=fit(1,scale=False); res['mnl_noscale_lam1']=acc(a); print('noscale obj lam1',round(fv,1))
res['shuffled_mnl_scale']=acc(np.append(rng.permutation(A[:NI]),0))
base=res['ctr_all_k10']
for k,v in res.items():
    m,se=boot(v); dm,dse=boot(v-base); print(f'{k:22s} acc {m:.4f} +-{se:.4f}   delta vs ctr_all_k10 {dm:+.4f} +-{dse:.4f}  z={dm/max(dse,1e-9):.1f}')
