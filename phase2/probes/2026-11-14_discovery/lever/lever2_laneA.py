"""Lever 2: lane A's own signal on held-out day-8 clicked slates (fit 6-7 Jan), vs smoothed CTR and decayed CTR,
and rank blends lane A + CTR variants. Paired user bootstrap."""
import sys, os, time, numpy as np, pandas as pd, polars as pl
R='/home/user/Huawei-TechArena-2026'
sys.path[:0]=[R+'/phase2/offer', R+'/venue/agents', R+'/toolkit', R]
os.environ.setdefault('N_THREADS','2')
from common import *
import venue_offer as vo
f,c,items,_=load(0.8); n=len(items); rng=np.random.default_rng(0)
D6=1736121600; DAY=86400; FE=D6+2*DAY
tr=f[f.timestamp<FE]; te=f[f.timestamp>=FE]
eid=tr.event_id.astype('category').cat.codes
hist=pl.DataFrame({'event_id':eid.values.astype(np.int64),'user_id':tr.u.values.astype(np.int64),
                   'item_id':tr.i.values.astype(np.int64),'timestamp':tr.timestamp.values.astype(np.int64),
                   'clicked':tr.clicked.values.astype(np.int8)})
t=time.time(); m=vo.fit_model(hist,[],n,max_rounds=3000,device='cpu'); print(f"lane A fit {time.time()-t:.0f}s",flush=True)
sl=slates(te)
# histories: user clicks before FE (what the venue model sees), last 50
ck=tr[tr.clicked==1].sort_values('timestamp')
H={u:list(zip(d.i.values,d.timestamp.values)) for u,d in ck.groupby('u')}
hs=[[(int(i),int(t),1) for i,t in H.get(u,[])[-50:]] for (u,_,_,_) in sl]
K=max(len(s[1]) for s in sl); cand=np.full((len(sl),K),-1,np.int64)
for r,(u,it,_,_) in enumerate(sl): cand[r,:len(it)]=it
P=np.asarray(m.score(hs,cand),float)
def ctr(tau=None,pn=20):
    w=np.ones(len(tr)) if tau is None else np.exp(-(FE-tr.timestamp.values)/(tau*3600))
    imp=np.bincount(tr.i,weights=w,minlength=n); clk=np.bincount(tr.i,weights=w*tr.clicked.values,minlength=n)
    g=clk.sum()/imp.sum(); return (clk+pn*g)/(imp+pn)
def ev_rows(Sc):  # per-slate score matrix -> acc, auc
    acc=np.empty(len(sl)); auc=np.full(len(sl),np.nan); us=np.array([s[0] for s in sl])
    for r,(u,it,ci,_) in enumerate(sl):
        s=Sc[r,:len(it)]; top=np.flatnonzero(s==s.max()); acc[r]=(ci in top)/len(top)
        o=np.delete(s,ci)
        if len(o): auc[r]=np.mean((s[ci]>o)+0.5*(s[ci]==o))
    return acc,auc,us
def mat(S): return np.where(cand>=0,S[np.maximum(cand,0)],-np.inf)
def z(M):  # logit, then global standardisation over valid cells
    M=np.log(np.clip(M,1e-6,1-1e-6)/(1-np.clip(M,1e-6,1-1e-6))); v=np.isfinite(M)&(cand>=0)
    return (M-M[v].mean())/M[v].std()
cold=np.array([len(h)==0 for h in hs]); print(f"held-out clicked slates {len(sl)}, cold {cold.mean():.3f}")
C20=mat(ctr()); D48=mat(ctr(48,20)); D24=mat(ctr(24,20))
ZA=z(np.where(cand>=0,P,0.5)); ZC=z(C20); ZD=z(D48)
cands={'laneA':P,'ctr_n20':C20,'dctr48':D48,'dctr24':D24}
for w in (0.5,1,2): cands[f'laneA+{w}*ctr']=ZA+w*ZC; cands[f'laneA+{w}*dctr48']=ZA+w*ZD
res={k:ev_rows(v) for k,v in cands.items()}
for ref in ('laneA','ctr_n20'):
    a0,u0,us=res[ref]
    print(f"\nvs {ref}: {'scorer':20s} acc     d_acc(SE)        auc     d_auc(SE)")
    for k,(a,u,_) in res.items():
        da,sa=boot_diff(a,a0,us); du,su=boot_diff(u,u0,us)
        print(f"   {k:22s} {a.mean():.4f} {da:+.4f}({sa:.4f})  {np.nanmean(u):.4f} {du:+.4f}({su:.4f})")
# key paired: blend with dctr vs blend with ctr at same weight (isolates decay)
print("\ndecay effect inside blend (dctr48 blend - ctr blend):")
for w in (0.5,1,2):
    a1,u1,us=res[f'laneA+{w}*dctr48']; a0,u0,_=res[f'laneA+{w}*ctr']
    print(f"  w={w}: d_acc {boot_diff(a1,a0,us)} d_auc {boot_diff(u1,u0,us)}")
# warm/cold split for best
for nm in ('laneA','ctr_n20','dctr48'):
    a,u,_=res[nm]; print(f"  {nm:8s} warm acc {a[~cold].mean():.4f} auc {np.nanmean(u[~cold]):.4f} | cold acc {a[cold].mean():.4f} auc {np.nanmean(u[cold]):.4f}")
# control: decayed CTR with permuted impression timestamps inside the blend
for r in range(3):
    ts=rng.permutation(tr.timestamp.values); w_=np.exp(-(FE-ts)/(48*3600))
    imp=np.bincount(tr.i,weights=w_,minlength=n); clk=np.bincount(tr.i,weights=w_*tr.clicked.values,minlength=n)
    g=clk.sum()/imp.sum(); Zp=z(mat((clk+20*g)/(imp+20)))
    a,u,us=ev_rows(ZA+1*Zp); a0,u0,_=res['laneA+1*ctr']
    print(f"  CONTROL permuted-time blend w=1 #{r}: d_acc {boot_diff(a,a0,us)} d_auc {boot_diff(u,u0,us)}")
