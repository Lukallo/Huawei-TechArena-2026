# H2b: rank-aware appeal. beta_r = min(1,(r+.5)/R0) fixed-shape scale in MNL with outside option; and rank-weighted CTR.
# Splits (leak-free, by time): A = fit first 80% events / test last 20%; B = fit 6-7 Jan / test 8 Jan.
import pandas as pd, numpy as np, json, sys
from scipy.optimize import minimize
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
ev=pd.DataFrame([json.loads(l) for l in open(D+'feedback.jsonl')]).sort_values(['timestamp','event_id']).reset_index(drop=True)
ev['rk']=ev.groupby('user_id').cumcount()
items=sorted({i for d in ev.displayed_items for i in d}); ix={k:j for j,k in enumerate(items)}; NI=len(items)
N=len(ev); S=np.full((N,3),NI)
for r,d in enumerate(ev.displayed_items):
    for c,i in enumerate(d): S[r,c]=ix[i]
y=np.array([(d.index(c) if isinstance(c,str) else 3) for d,c in zip(ev.displayed_items,ev.clicked_item)])
rk=ev.rk.values; uid=ev.user_id.values; ts=ev.timestamp.values; full=(S<NI).sum(1)==3
rng=np.random.default_rng(0)
def beta(R0): return np.minimum(1,(np.arange(40)+.5)/R0)
def ctr(mask,k,w):
    imp=np.zeros(NI+1); np.add.at(imp,S[mask].ravel(),np.repeat(w[mask],3))
    m=mask&(y<3); cl=np.zeros(NI+1); np.add.at(cl,S[m,y[m]],w[m]); p0=cl.sum()/imp[:NI].sum(); return (cl+k*p0)/(imp+k)
def fit(mask,lam,be):
    St=S[mask]; yt=y[mask]; rt=rk[mask]; nt=len(yt); bt=be[rt][:,None]
    def f(th):
        a=th[:NI+1]; b=th[NI+1:]
        u=bt*a[St]; u[St==NI]=-1e9
        U=np.concatenate([u,b[rt][:,None]],1); U-=U.max(1,keepdims=True); P=np.exp(U); P/=P.sum(1,keepdims=True)
        nll=-np.log(P[np.arange(nt),yt]+1e-300).sum(); G=P; G[np.arange(nt),yt]-=1
        ga=np.zeros(NI+1); np.add.at(ga,St.ravel(),(G[:,:3]*(St<NI)*bt).ravel()); ga[NI]=0; ga[:NI]+=2*lam*a[:NI]
        gb=np.zeros(20); np.add.at(gb,rt,G[:,3]); return nll+lam*(a[:NI]**2).sum(), np.concatenate([ga,gb])
    r=minimize(f,np.zeros(NI+21),jac=True,method='L-BFGS-B',options={'maxiter':400}); return r.x[:NI+1]
def run(name,tr,te):
    te=te&(y<3)&full; print(f'\n== split {name}: train events {tr.sum()}, test clicked slates {te.sum()}, mean test rank {rk[te].mean():.1f}')
    def acc(score):
        sc=score[S[te]]+1e-9*rng.random((te.sum(),3)); return (sc.argmax(1)==y[te]).astype(float)
    def boot(v):
        g=pd.DataFrame({'u':uid[te],'v':v}).groupby('u').v.agg(['sum','size']); s=g['sum'].values; n=g['size'].values
        k=rng.integers(0,len(g),(1000,len(g))); return v.mean(), np.std(s[k].sum(1)/n[k].sum(1))
    res={'ctr_all_k10':acc(ctr(tr,10,np.ones(N)))}
    for R0 in [6,10,14]:
        res[f'wctr_R{R0}_k5']=acc(ctr(tr,5,beta(R0)[rk]))
    res['ctr_rk>=2_k10']=acc(ctr(tr&(rk>=2),10,np.ones(N)))
    res['mnl_flat_lam1']=acc(fit(tr,1,np.ones(40)))
    for R0 in [8,14,20]:
        for lam in [0.5,1.5]:
            a=fit(tr,lam,beta(R0)); res[f'mnl_R{R0}_lam{lam}']=acc(a)
    res['shuffled_last']=acc(np.append(rng.permutation(a[:NI]),0))
    base=res['ctr_all_k10']
    for k,v in res.items():
        m,se=boot(v); dm,dse=boot(v-base); print(f'{k:18s} acc {m:.4f} +-{se:.4f}  delta {dm:+.4f} +-{dse:.4f}  z={dm/max(dse,1e-9):+.1f}')
cut=int(N*0.8); run('A 80/20',np.arange(N)<cut,np.arange(N)>=cut)
d2=ts.min()+2*86400; run('B 6-7Jan/8Jan',ts<d2,ts>=d2)
