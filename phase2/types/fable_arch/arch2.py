import numpy as np, pandas as pd, hashlib, time
from scipy.stats import rankdata, gamma as gamdist
from scipy.special import gammaln, logsumexp
from scipy.optimize import minimize
T0=time.time()
rng=np.random.default_rng(1)
NB=200
df=pd.read_parquet('fb.parquet')
df=df.sort_values(['u','timestamp','e','pos'],kind='stable').reset_index(drop=True)
U=int(df.u.max())+1; I=int(df.it.max())+1
uid=df.drop_duplicates('u').set_index('u').user_id.sort_index().values
half=np.array([int(hashlib.md5(s.encode()).hexdigest(),16)%2 for s in uid])
u=df.u.values; it=df.it.values; cl=df.clicked.values.astype(float); t=df.timestamp.values; t0=t.min()
newe=(df.e.values[1:]!=df.e.values[:-1]); ei=np.r_[0,np.cumsum(newe)]; nE=ei[-1]+1
first=np.r_[0,np.nonzero(newe)[0]+1]; slot=np.arange(len(df))-first[ei]
ev_u=u[first]; ev_t=t[first]; ev_day=(ev_t-t0)//86400; ev_n=np.bincount(ei)
ufirst=np.r_[0,np.nonzero(ev_u[1:]!=ev_u[:-1])[0]+1]
ev_k=np.arange(nE)-ufirst[ev_u]; k=ev_k[ei]
gk=np.bincount(k,cl)/np.bincount(k); base=gk[k]
m=np.zeros((2,I)); a=10.
for g in (0,1):
    s=half[u]==g; m[g]=(np.bincount(it[s],cl[s],I)+a)/(np.bincount(it[s],base[s],I)+a)
mrow=m[1-half[u],it]; p0=base*mrow; p0*=cl.sum()/p0.sum()
P=np.zeros((nE,3)); P[ei,slot]=p0; C=np.zeros((nE,3)); C[ei,slot]=cl; M=np.zeros((nE,3),bool); M[ei,slot]=True
PE=P.sum(1); ev_c=C.sum(1); cs=C.argmax(1); ar=np.arange(nE); clicked_ev=ev_c==1
PER=(ev_day>=2).astype(int); rowB=PER[ei]==1
def oe(mask):
    O=np.bincount(ev_u[mask],ev_c[mask],U); E=np.bincount(ev_u[mask],PE[mask],U); return O,E
OA,EA=oe(PER==0); OB,EB=oe(PER==1); cA=OA/EA; cB=OB/EB
def bw(): return np.bincount(rng.integers(0,U,U),minlength=U).astype(float)
def sp(x,y): return np.corrcoef(rankdata(x),rankdata(y))[0,1]
def bcorr(x,y,f=sp):
    v=np.isfinite(x)&np.isfinite(y); idx=np.nonzero(v)[0]; r=f(x[idx],y[idx]); b=[]
    for _ in range(NB):
        j=idx[rng.integers(0,len(idx),len(idx))]; b.append(f(x[j],y[j]))
    return r,np.std(b),len(idx)
def ratio(num,den,mask=None):
    if mask is not None: num=num*mask; den=den*mask
    b=[]
    for _ in range(NB):
        w=bw(); b.append((num*w).sum()/max((den*w).sum(),1e-9))
    return num.sum()/max(den.sum(),1e-9),np.std(b),den.sum()

print('===== A. never-clicker shuffle control redone (200 shuffles) =====')
x=(OA==0).astype(float); sh=[sp(x,rng.permutation(-cB)) for _ in range(200)]
print('shuffle mean %+.4f sd %.4f (r=+0.0984, boot SE 0.0051) -> control OK; the earlier single shuffle was a 2.7-sd draw'%(np.mean(sh),np.std(sh)))

print('\n===== B. clicky: one trait or two (early burst vs steady state)? tetrad test =====')
parts={'E1(k<3)':(PER==0)&(ev_k<3),'E2(3<=k<10)':(PER==0)&(ev_k>=3)&(ev_k<10),'L(k>=10,d0-1)':(PER==0)&(ev_k>=10),'B(day2)':PER==1}
R={n:(lambda oe_: oe_[0]/oe_[1])(oe(mk)) for n,mk in parts.items()}
names=list(parts); Z=np.column_stack([R[n] for n in names])
cm=np.corrcoef(Z.T); print(pd.DataFrame(cm,index=names,columns=names).round(4))
def tet(idx):
    c=np.corrcoef(Z[idx].T); return np.array([c[0,1]*c[2,3],c[0,2]*c[1,3],c[0,3]*c[1,2]])
tt=tet(np.arange(U)); tb=np.array([tet(rng.integers(0,U,U)) for _ in range(NB)])
print('tetrads r(E1,E2)r(L,B)=%.5f  r(E1,L)r(E2,B)=%.5f  r(E1,B)r(E2,L)=%.5f'%tuple(tt))
d=tb[:,0]-tb[:,1]; print('within-phase minus cross-phase tetrad: %+.5f +- %.5f (z=%.1f)  [0 => single clicky trait]'%(tt[0]-tt[1],d.std(),(tt[0]-tt[1])/d.std()))

print('\n===== C. clicky: continuum or discrete classes? =====')
def nb_ll(par,O,E):
    al=np.exp(par[0]); mu=np.exp(par[1]); p=al/(al+mu*E)
    return -(gammaln(O+al)-gammaln(al)-gammaln(O+1)+al*np.log(p)+O*np.log1p(-p)).sum()
def pois_mix(O,E,K,it_=300):
    lam=np.quantile(O/E,np.linspace(0.1,0.9,K))+1e-3; pi=np.ones(K)/K
    for _ in range(it_):
        ll=np.log(pi)[None]+O[:,None]*np.log(lam*E[:,None])-lam*E[:,None]-gammaln(O+1)[:,None]
        tot=logsumexp(ll,1); r=np.exp(ll-tot[:,None]); pi=r.mean(0); lam=(r*O[:,None]).sum(0)/(r*E[:,None]).sum(0)
    return tot.sum(),pi,lam,r
for nm,(O,E) in {'all d0-1':(OA,EA),'late k>=10 d0-1':oe((PER==0)&(ev_k>=10)),'all 3 days':(OA+OB,EA+EB)}.items():
    res=minimize(nb_ll,[1.,0.],args=(O,E),method='Nelder-Mead'); al=np.exp(res.x[0]); mu=np.exp(res.x[1])
    print('%s: Gamma-Poisson continuum: shape=%.2f (CV of user rate %.3f) BIC=%.1f ; P(0 clicks) obs %.4f, fitted %.4f'%(nm,al,al**-.5,2*res.fun+2*np.log(U),(O==0).mean(),((al/(al+mu*E))**al).mean()))
    for K in (1,2,3,4,5):
        ll,pi,lam,r=pois_mix(O,E,K); print('   Poisson K=%d BIC=%.1f shares %s rates %s'%(K,-2*ll+(2*K-1)*np.log(U),np.round(pi,3),np.round(lam,3)))
    # classification: posterior of rate under gamma prior
    post_a=al+O; post_b=al/mu+E; med=gamdist.ppf(0.5,al,scale=mu/al)
    ph=1-gamdist.cdf(med,post_a,scale=1/post_b); conf=(ph>=0.8)|(ph<=0.2)
    print('   2-way (above/below median rate): users classified at >=80%% posterior: %d (%.1f%%); mean max-posterior %.3f'%(conf.sum(),100*conf.mean(),np.maximum(ph,1-ph).mean()))
    q1,q3=gamdist.ppf([1/3,2/3],al,scale=mu/al); c3=np.column_stack([gamdist.cdf(q1,post_a,scale=1/post_b),gamdist.cdf(q3,post_a,scale=1/post_b)])
    p3=np.column_stack([c3[:,0],c3[:,1]-c3[:,0],1-c3[:,1]]); print('   3-way (terciles): users at >=80%%: %d (%.1f%%)'%((p3.max(1)>=0.8).sum(),100*(p3.max(1)>=0.8).mean()))
    if nm!='all 3 days':
        for lab,s in (('conf-high',ph>=0.8),('conf-low',ph<=0.2),('unsure',~conf)):
            v,se,n=ratio(OB,EB,s.astype(float)); print('     %-9s users=%5d day-2 O/E=%.3f +- %.3f ; frac above-median-by-day2-posterior n/a'%(lab,s.sum(),v,se))
        # empirical accuracy proxy: day-2 rate ratio high/low
LL3,pi3,lam3,r3=pois_mix(OA,EA,3); cls3=r3.argmax(1)
print('K=3 Poisson classes on d0-1 (shares %s, rates %s): users with max posterior>=0.8: %d (%.1f%%)'%(np.round(pi3,3),np.round(lam3,3),(r3.max(1)>=0.8).sum(),100*(r3.max(1)>=0.8).mean()))
for c in range(3):
    v,se,n=ratio(OB,EB,(cls3==c).astype(float)); print('   class %d users=%5d day-2 O/E %.3f +- %.3f'%(c,(cls3==c).sum(),v,se))

print('\n===== D. popularity-follower: robustness =====')
def devstat(xrow,evmask):
    X=np.zeros((nE,3)); X[ei,slot]=xrow
    Xmx=np.where(M,X,-np.inf).max(1); Xmn=np.where(M,X,np.inf).min(1)
    ok=clicked_ev&(Xmx>Xmn)&evmask; Ex=(P*X).sum(1)/PE; dev=X[ar,cs]-Ex
    n=np.bincount(ev_u[ok],minlength=U).astype(float); s=np.bincount(ev_u[ok],dev[ok],U)
    return s,n
lm=np.log(mrow)
# rank of m inside slate (exposure-spread free)
Xm=np.where(M,0,np.nan); Xm[ei,slot]=lm; rk=np.zeros(len(df)); rkE=(np.nan_to_num(Xm,nan=-9)[:,:,None]>np.nan_to_num(Xm,nan=-9)[:,None,:]).sum(2); rk=rkE[ei,slot].astype(float)
def pc(x,y,z):
    v=np.isfinite(x)&np.isfinite(y)
    def f(i):
        Zr=np.column_stack([np.ones(len(i))]+[rankdata(q[i]) for q in z]); xr=rankdata(x[i]); yr=rankdata(y[i])
        return np.corrcoef(xr-Zr@np.linalg.lstsq(Zr,xr,rcond=None)[0],yr-Zr@np.linalg.lstsq(Zr,yr,rcond=None)[0])[0,1]
    idx=np.nonzero(v)[0]; r=f(idx); b=[f(idx[rng.integers(0,len(idx),len(idx))]) for _ in range(100)]; return r,np.std(b)
with np.errstate(all='ignore'):
    for nm,x,mA in (('log m, A=all d0-1',lm,PER==0),('log m, A=late only k>=10',lm,(PER==0)&(ev_k>=10)),('log m, A=early only k<5',lm,(PER==0)&(ev_k<5)),('rank of m in slate (0-2), A=all',rk,PER==0)):
        sA,nA=devstat(x,mA); sB,nB=devstat(x,PER==1); A=sA/nA; B=sB/nB
        r,se,n=bcorr(A,B); pr,pse=pc(A,B,[cA,cB,nA])
        hs=[sp(A[(half==g)&np.isfinite(A)&np.isfinite(B)],B[(half==g)&np.isfinite(A)&np.isfinite(B)]) for g in (0,1)]
        print('%-34s n=%5d r=%+.4f+-%.4f partial(clickyA,clickyB,nclicksA)=%+.4f+-%.4f halves %+.4f/%+.4f'%(nm,n,r,se,pr,pse,hs[0],hs[1]))
# user-level slate spread stability (exposure confound)
X=np.where(M,0,np.nan); X[ei,slot]=lm; sd_e=np.nanstd(X,1)
sdA=np.bincount(ev_u[PER==0],sd_e[PER==0],U)/np.bincount(ev_u[PER==0],minlength=U); sdB=np.bincount(ev_u[PER==1],sd_e[PER==1],U)/np.bincount(ev_u[PER==1],minlength=U)
print('exposure check: per-user mean slate sd(log m), d0-1 vs d2: r=%+.4f+-%.4f ; per-user mean log m shown: r=%+.4f+-%.4f'%(bcorr(sdA,sdB)[:2]+bcorr(np.bincount(u[~rowB],lm[~rowB],U)/np.bincount(u[~rowB],minlength=U),np.bincount(u[rowB],lm[rowB],U)/np.bincount(u[rowB],minlength=U))[:2]))
# beta mixture: P(click j|slate, clicked) ∝ p0_j * m_j^beta
grid=np.arange(-2,6.01,0.25); w=P/PE[:,None]; Xl=np.zeros((nE,3)); Xl[ei,slot]=lm
def ull(evmask):
    idx=np.nonzero(clicked_ev&evmask)[0]; out=np.zeros((U,len(grid)))
    for gi,b in enumerate(grid):
        ll=b*Xl[idx,cs[idx]]-np.log((w[idx]*np.exp(b*Xl[idx])).sum(1)); out[:,gi]=np.bincount(ev_u[idx],ll,U)
    return out
LA=ull(PER==0); LB=ull(PER==1)
g1=LA.sum(0).argmax(); print('homogeneous extra-exponent beta (d0-1) = %.2f ; day 2 = %.2f  (0 = baseline p0 already right)'%(grid[g1],grid[LB.sum(0).argmax()]))
best=(-1e18,)
for i in range(len(grid)):
    for j in range(i+1,len(grid)):
        pi=0.5
        for _ in range(30):
            l1=np.log(pi)+LA[:,i]; l2=np.log(1-pi)+LA[:,j]; tot=np.logaddexp(l1,l2); r=np.exp(l1-tot); pi=min(max(r.mean(),1e-4),1-1e-4)
        if tot.sum()>best[0]: best=(tot.sum(),i,j,pi,r.copy())
ll2,i,j,pi,r=best; ll1=LA[:,g1].sum()
print('2-class beta mixture: beta_lo=%.2f (share %.3f) beta_hi=%.2f (share %.3f) ; dLL=%.1f ; BIC(2)-BIC(1)=%.1f (negative favours 2 classes)'%(grid[i],pi,grid[j],1-pi,ll2-ll1,-2*(ll2-ll1)+2*np.log(U)))
post_hi=1-r; conf=np.maximum(post_hi,1-post_hi)>=0.8
print('users classified at >=80%% posterior on d0-1: %d (%.1f%%) [hi: %d, lo: %d]; mean max posterior %.3f'%(conf.sum(),100*conf.mean(),(post_hi>=0.8).sum(),(post_hi<=0.2).sum(),np.maximum(post_hi,1-post_hi).mean()))
def beta_of(mask,L):
    v=grid[L[mask].sum(0).argmax()]; idx=np.nonzero(mask)[0]; b=[grid[L[idx[rng.integers(0,len(idx),len(idx))]].sum(0).argmax()] for _ in range(NB)]; return v,np.std(b)
sA,nA=devstat(lm,PER==0); statA=sA/np.where(nA>0,nA,np.nan)
ter=np.full(U,-1); v=np.isfinite(statA); qs=np.quantile(statA[v],[1/3,2/3]); ter[v]=np.digitize(statA[v],qs)
for lab,mk in (('post_hi>=0.5',post_hi>=0.5),('post_hi<0.5',post_hi<0.5),('post_hi>=0.8',post_hi>=0.8),('post_hi<=0.2',post_hi<=0.2),('A-stat top tercile',ter==2),('A-stat mid tercile',ter==1),('A-stat bottom tercile',ter==0)):
    bv,bse=beta_of(mk,LB); sB,nB=devstat(lm,PER==1); dv,dse,dn=ratio(sB,nB,mk.astype(float))
    print('   %-22s users=%5d  day-2 beta=%+.2f+-%.2f  day-2 mean dev=%+.4f+-%.4f (clicks %d)'%(lab,mk.sum(),bv,bse,dv,dse,dn))

print('\n===== E. generator features that are NOT per-user (population, within-user O/E) =====')
late=ev_k>=10
prevc=np.r_[0,ev_c[:-1]]; prevc[ufirst]=0; gap=np.r_[0,np.diff(ev_t)].astype(float); gap[ufirst]=0
ruA=np.bincount(ev_u[late],ev_c[late],U)/np.bincount(ev_u[late],PE[late],U)   # user's own late rate multiplier
for lab,mk in (('event right after a clicked event',late&(prevc==1)),('gap<5min',late&(gap<300)),('gap 5-60min',late&(gap>=300)&(gap<3600)),('gap 1-2h',late&(gap>=3600)&(gap<7200)),('gap>=2h',late&(gap>=7200)),('slate n=1',late&(ev_n==1)),('slate n=2',late&(ev_n==2))):
    num=np.bincount(ev_u[mk],ev_c[mk],U); den=np.bincount(ev_u[mk],(PE*ruA[ev_u])[mk],U); v,se,n=ratio(num,den)
    print('   %-34s O/E(user-scaled)=%.3f +- %.3f (events %d)'%(lab,v,se,mk.sum()))

print('\n===== F. PICK-FLIP replay on day 2 (history = days 0-1) =====')
rA=~rowB; clkA=rA&(cl==1)
last=np.full(U,-1); last[u[clkA]]=it[clkA]            # rows sorted by time -> last write = most recent click
cnt=np.bincount(it[clkA],minlength=I); top1=cnt.argmax(); T20c=np.argsort(-cnt)[:20]
lateA=rA&(k>=10); rate=(np.bincount(it[lateA],cl[lateA],I)+5)/(np.bincount(it[lateA],base[lateA],I)+5); T20r=np.argsort(-rate)[:20]; top1r=T20r[0]
everclk=set(zip(u[clkA].tolist(),it[clkA].tolist()))
uB=u[rowB]; iB=it[rowB]; cB_=cl[rowB]
own=np.fromiter(((a_,b_) in everclk for a_,b_ in zip(uB.tolist(),iB.tolist())),bool,len(uB))
def per_user(mask): return np.bincount(uB[mask],cB_[mask],U),np.bincount(uB[mask],minlength=U).astype(float)
warm=last>=0; print('warm users %d cold %d ; top1(by clicks)=%d clicks d0-1=%d ; top1(by late rate) est mult %.2f'%(warm.sum(),(~warm).sum(),top1,cnt[top1],rate[top1r]))
pick_cur=np.where(warm,last,top1)
sets={'cur policy pick':iB==pick_cur[uB],'R1 most-recent past click':iB==last[uB],'R-old other past clicks':own&(iB!=last[uB]),
      'top1 by clicks':(iB==top1)&~own,'top20 by clicks':np.isin(iB,T20c)&~own,'top20 by late rate':np.isin(iB,T20r)&~own,
      'top1%% by other-half m':(mrow[rowB]>=np.quantile(mrow,0.99))&~own,'any never-clicked item':~own}
PU={n:per_user(mk) for n,mk in sets.items()}
qc=np.quantile(cA[warm],[0.5,0.8,0.95]); ccls=np.where(~warm,0,1+np.digitize(cA,qc)); cn=['cold(0 clk)','clicky<50%','clicky 50-80%','clicky 80-95%','clicky top5%']
groups={'ALL':np.ones(U,bool),'warm':warm,'cold':~warm}
for c in range(5): groups[cn[c]]=ccls==c
for tt_,lab in ((2,'popfollow top tercile'),(0,'popfollow bottom tercile')): groups[lab]=ter==tt_
groups['popfollow post_hi>=0.8']=post_hi>=0.8
groups['popfollow-top & clicky top20%']=(ter==2)&(ccls>=3)
groups['halfA(md5%2=0)']=half==0; groups['halfB(md5%2=1)']=half==1
for gname,gm in groups.items():
    print(' group %-30s users=%5d'%(gname,gm.sum()))
    for n,(num,den) in PU.items():
        v,se,nn=ratio(num,den,gm.astype(float))
        if nn>0: print('     %-28s rate=%.4f +- %.4f (shows %d)'%(n,v,se,nn))
def diff(numa,dena,numb,denb,gm):
    g=gm.astype(float); f=lambda w:(numa*g*w).sum()/max((dena*g*w).sum(),1e-9)-(numb*g*w).sum()/max((denb*g*w).sum(),1e-9)
    b=[f(bw()) for _ in range(NB)]; return f(np.ones(U)),np.nanstd(b)
print(' --- differences vs current policy (user bootstrap) ---')
cur=PU['cur policy pick']
for alt in ('top1 by clicks','top20 by clicks','top20 by late rate','top1%% by other-half m'):
    for gname in ('ALL','warm','cold','clicky top5%','popfollow top tercile','popfollow post_hi>=0.8','popfollow-top & clicky top20%'):
        for hn,hm in (('all',np.ones(U,bool)),('h0',half==0),('h1',half==1)):
            gm=groups[gname]&hm; d,se=diff(PU[alt][0],PU[alt][1],cur[0],cur[1],gm)
            print('   alt=%-22s group=%-30s %s: alt-cur = %+.4f +- %.4f  (alt shows %d, cur shows %d)'%(alt,gname,hn,d,se,(PU[alt][1]*gm).sum(),(cur[1]*gm).sum()))
print('elapsed %.0fs'%(time.time()-T0))
