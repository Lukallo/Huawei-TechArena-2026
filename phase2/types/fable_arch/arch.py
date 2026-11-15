import numpy as np, pandas as pd, hashlib, time
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
T0=time.time()
rng=np.random.default_rng(0)
NB=200; NS=20
df=pd.read_parquet('fb.parquet')
df=df.sort_values(['u','timestamp','e','pos'],kind='stable').reset_index(drop=True)
U=int(df.u.max())+1; I=int(df.it.max())+1
uid=df.drop_duplicates('u').set_index('u').user_id.sort_index().values
half=np.array([int(hashlib.md5(s.encode()).hexdigest(),16)%2 for s in uid])
u=df.u.values; it=df.it.values; cl=df.clicked.values.astype(float); t=df.timestamp.values; t0=t.min()
newe=(df.e.values[1:]!=df.e.values[:-1]); ei=np.r_[0,np.cumsum(newe)]; nE=ei[-1]+1
first=np.r_[0,np.nonzero(newe)[0]+1]
slot=np.arange(len(df))-first[ei]
ev_u=u[first]; ev_t=t[first]; ev_day=(ev_t-t0)//86400; ev_n=np.bincount(ei)
ufirst=np.r_[0,np.nonzero(ev_u[1:]!=ev_u[:-1])[0]+1]
ev_k=np.arange(nE)-ufirst[ev_u]; k=ev_k[ei]
print('rows',len(df),'events',nE,'users',U,'items',I,'half sizes',np.bincount(half))
# ---------- baseline p0 = g(k) * item multiplier from the OTHER md5 half
gk=np.bincount(k,cl)/np.bincount(k); base=gk[k]
m=np.zeros((2,I)); a=10.
for g in (0,1):
    s=half[u]==g
    m[g]=(np.bincount(it[s],cl[s],I)+a)/(np.bincount(it[s],base[s],I)+a)
mrow=m[1-half[u],it]; p0=base*mrow; p0*=cl.sum()/p0.sum()
P=np.zeros((nE,3)); P[ei,slot]=p0; C=np.zeros((nE,3)); C[ei,slot]=cl; M=np.zeros((nE,3),bool); M[ei,slot]=True
PE=P.sum(1); ev_c=C.sum(1); assert ev_c.max()==1; cs=C.argmax(1); ar=np.arange(nE)
cumP=np.cumsum(P,1)/PE[:,None]
PER_D=(ev_day>=2).astype(int)          # 0 = days 0-1, 1 = day 2
PER_OE=(ev_k%2).astype(int)            # secondary split: odd/even event index (all days)
OA=np.bincount(ev_u[PER_D==0],ev_c[PER_D==0],U); EA=np.bincount(ev_u[PER_D==0],PE[PER_D==0],U)
OB=np.bincount(ev_u[PER_D==1],ev_c[PER_D==1],U); EB=np.bincount(ev_u[PER_D==1],PE[PER_D==1],U)
cA=OA/EA; cB=OB/EB
print('clicks/user A %.3f B %.3f ; users with >=1 click A %.3f B %.3f'%(OA.mean(),OB.mean(),(OA>0).mean(),(OB>0).mean()))

def sp(x,y): return np.corrcoef(rankdata(x),rankdata(y))[0,1]
def partial(x,y,Z):
    Zr=np.column_stack([np.ones(len(x))]+[rankdata(z) for z in Z]); xr=rankdata(x); yr=rankdata(y)
    bx=np.linalg.lstsq(Zr,xr,rcond=None)[0]; by=np.linalg.lstsq(Zr,yr,rcond=None)[0]
    return np.corrcoef(xr-Zr@bx,yr-Zr@by)[0,1]
RES=[]
def stab(name,SA,SB,disp=None,pop=None,do_partial=True,quiet=False):
    """SA,SB: (U,) or (U,d). user bootstrap."""
    SA=np.asarray(SA,float).reshape(U,-1); SB=np.asarray(SB,float).reshape(U,-1); d=SA.shape[1]
    V=np.isfinite(SA)&np.isfinite(SB)
    uu=np.repeat(np.arange(U),d).reshape(U,d)
    def calc(users):
        v=V[users]; x=SA[users][v]; y=SB[users][v]; w=uu[users][v]
        if len(x)<30 or np.std(x)==0 or np.std(y)==0: return np.nan,np.nan
        r=sp(x,y); pr=partial(x,y,[cA[w],cB[w]]) if do_partial else np.nan
        return r,pr
    allu=np.arange(U); r,pr=calc(allu); n=int(V.sum()); nu=int(V.any(1).sum())
    if not np.isfinite(r):
        out=dict(name=name,n=n,r=np.nan)
        if not quiet: RES.append(out)
        print(name,'n=',n,'too few'); return out
    bs=np.array([calc(rng.integers(0,U,U)) for _ in range(NB)]); se=np.nanstd(bs[:,0]); pse=np.nanstd(bs[:,1])
    v=V; x=SA[v]; y=SB[v]; sh=np.array([sp(x,rng.permutation(y)) for _ in range(20)])
    hr=[]
    for g in (0,1):
        us=np.nonzero(half==g)[0]; rr,_=calc(us); nh=int(V[us].sum()); hr.append((rr,1/np.sqrt(max(nh-3,1))))
    ok=bool((abs(r)>=2.5*se) and (abs(sh[0])<=2*se) and all(np.sign(h[0])==np.sign(r) and abs(h[0])>=2*h[1] for h in hr))
    okp=bool(abs(pr)>=2.5*pse) if do_partial else True
    out=dict(name=name,n=n,nu=nu,r=r,se=se,pr=pr,pse=pse,shuf=sh[0],shsd=sh.std(),h0=hr[0][0],h0se=hr[0][1],h1=hr[1][0],h1se=hr[1][1],disp=disp,pop=pop,ok=ok,okp=okp)
    if not quiet: RES.append(out)
    print('%-28s n=%6d r=%+.4f+-%.4f (z=%.1f) partial=%+.4f+-%.4f shuf=%+.4f(sd %.4f) halves %+.4f+-%.4f / %+.4f+-%.4f  disp=%s pop=%s  %s'%(
        name,n,r,se,r/se,pr,pse,sh[0],sh.std(),hr[0][0],hr[0][1],hr[1][0],hr[1][1],disp,pop,'PASS' if ok and okp else ('PASS-raw/FAIL-partial' if ok else 'FAIL')),flush=True)
    return out
def ustat(dev,per):
    out=[]
    for p in (0,1):
        s=np.isfinite(dev)&(per==p); n=np.bincount(ev_u[s],minlength=U).astype(float); n[n==0]=np.nan
        out.append(np.bincount(ev_u[s],dev[s],U)/n)
    return out
def boot_mean_user(dev):
    s=np.isfinite(dev); su=np.bincount(ev_u[s],dev[s],U); nu=np.bincount(ev_u[s],minlength=U).astype(float)
    b=[]
    for _ in range(NB):
        w=np.bincount(rng.integers(0,U,U),minlength=U); b.append((su*w).sum()/(nu*w).sum())
    return su.sum()/nu.sum(), np.std(b), int(nu.sum())
clicked_ev=ev_c==1
def within(name,xrow,restrict=None):
    """within-slate choice deviation: x(clicked) - E_p0[x|slate], slates where x varies."""
    X=np.zeros((nE,3)); X[ei,slot]=xrow
    Xmx=np.where(M,X,-np.inf).max(1); Xmn=np.where(M,X,np.inf).min(1)
    inf_=clicked_ev&(Xmx>Xmn)
    if restrict is not None: inf_&=restrict
    Ex=(P*X).sum(1)/PE
    dev=np.where(inf_,X[ar,cs]-Ex,np.nan)
    pm,pse,pn=boot_mean_user(dev)
    A,B=ustat(dev,PER_D)
    vo=np.nanvar(A); vn=[]
    idx=np.nonzero(inf_)[0]
    for _ in range(NS):
        r=rng.random(len(idx)); sl=(r>cumP[idx,0]).astype(int)+(r>cumP[idx,1]); sl=np.minimum(sl,ev_n[idx]-1)
        dn=np.full(nE,np.nan); dn[idx]=X[idx,sl]-Ex[idx]; vn.append(np.nanvar(ustat(dn,PER_D)[0]))
    vn=np.array(vn); disp='%.3f (null 1+-%.3f)'%(vo/vn.mean(),vn.std()/vn.mean()); pop='%+.4f+-%.4f (n=%d)'%(pm,pse,pn)
    o=stab(name,A,B,disp,pop)
    A2,B2=ustat(dev,PER_OE); o2=stab(name+' [odd/even]',A2,B2,quiet=True)
    o['oe']=(o2.get('r',np.nan),o2.get('se',np.nan))
    return dev
def userlevel(name,x,mask):
    """within-user deviation: mean x over clicked events - E_p0[x | user's events]."""
    def comp(per,cv):
        out=[]
        for p in (0,1):
            s=mask&(per==p)&np.isfinite(x)
            Ex=np.bincount(ev_u[s],(PE*x)[s],U)/np.bincount(ev_u[s],PE[s],U)
            sc=s&(cv==1); n=np.bincount(ev_u[sc],minlength=U).astype(float); n[n==0]=np.nan
            out.append(np.bincount(ev_u[sc],x[sc],U)/n-Ex)
        return out
    A,B=comp(PER_D,ev_c)
    s=mask&np.isfinite(x); Exu=np.bincount(ev_u[s],(PE*x)[s],U)/np.bincount(ev_u[s],PE[s],U)
    sc=s&clicked_ev; den=np.bincount(ev_u[sc],minlength=U).astype(float); num=np.bincount(ev_u[sc],x[sc],U)-den*np.nan_to_num(Exu)
    b=[]
    for _ in range(NB):
        w=np.bincount(rng.integers(0,U,U),minlength=U); b.append((num*w).sum()/(den*w).sum())
    pop='%+.4f+-%.4f (n=%d)'%(num.sum()/den.sum(),np.std(b),den.sum())
    vo=np.nanvar(A); vn=[]
    sA=mask&(PER_D==0); r=np.bincount(ev_u[sA],ev_c[sA],U)/np.bincount(ev_u[sA],PE[sA],U)
    for _ in range(NS):
        cv=(rng.random(nE)<PE*r[ev_u]).astype(float); vn.append(np.nanvar(comp(PER_D,cv)[0]))
    vn=np.array(vn); disp='%.3f (null 1+-%.3f)'%(vo/vn.mean(),vn.std()/vn.mean())
    o=stab(name,A,B,disp,pop)
    A2,B2=comp(PER_OE,ev_c); o2=stab(name+' [odd/even]',A2,B2,quiet=True); o['oe']=(o2.get('r',np.nan),o2.get('se',np.nan))

print('\n===== 1. CLICKY AXIS =====')
vn=[]
sA=PER_D==0
for _ in range(NS):
    cv=(rng.random(nE)<PE); vn.append(np.var(np.bincount(ev_u[sA],cv[sA],U)/EA))
vn=np.array(vn); dc='%.3f (null 1+-%.3f)'%(np.var(cA)/vn.mean(),vn.std()/vn.mean())
stab('clicky: O/E all (d0-1 -> d2)',cA,cB,dc,do_partial=False)
def oe(mask):
    O=np.bincount(ev_u[mask],ev_c[mask],U); E=np.bincount(ev_u[mask],PE[mask],U); return O/E,O,E
cE,OE_,EE_=oe(sA&(ev_k<5)); cL,OL_,EL_=oe(sA&(ev_k>=10))
stab('clicky-early: k<5 -> d2',cE,cB,do_partial=False)
stab('clicky-late: k>=10 d0-1 -> d2',cL,cB,do_partial=False)
stab('never-clicker: 0 clicks d0-1',(OA==0).astype(float),-cB,'P(0 clk A)=%.4f, homog-null %.4f'%((OA==0).mean(),np.exp(-EA).mean()),do_partial=False)
def jreg(us):
    X=np.column_stack([np.ones(len(us)),rankdata(cE[us])/len(us),rankdata(cL[us])/len(us)]); y=rankdata(cB[us])/len(us)
    return np.linalg.lstsq(X,y,rcond=None)[0][1:]
b=jreg(np.arange(U)); bb=np.array([jreg(rng.integers(0,U,U)) for _ in range(NB)])
print('joint rank-regression of day-2 clicky on [early k<5, late k>=10]: beta_early=%+.4f+-%.4f beta_late=%+.4f+-%.4f ; spearman(early,late)=%.4f'%(b[0],bb[:,0].std(),b[1],bb[:,1].std(),sp(cE,cL)))
print('zero-click users d0-1: %d ; of them zero on d2: %.3f (others: %.3f)'%((OA==0).sum(),(OB[OA==0]==0).mean(),(OB[OA>0]==0).mean()))
print('day-2 clicks per user by #clicks d0-1:')
nevB=np.bincount(ev_u[PER_D==1],minlength=U)
for c in range(0,11):
    s=(np.minimum(OA,10)==c)
    if s.sum()>20: print('  A clicks=%2d users=%5d  d2 O/E=%.3f +- %.3f  d2 slate rate=%.4f'%(c,s.sum(),OB[s].sum()/EB[s].sum(),np.sqrt(OB[s].sum())/EB[s].sum(),OB[s].sum()/nevB[s].sum()))

print('\n===== 2. WITHIN-SLATE CHOICE ARCHETYPES (which item of the slate gets the click) =====')
within('popularity-follower (log m)',np.log(mrow))
within('position (mean slot)',slot.astype(float))
within('position (slot0 share)',(slot==0).astype(float))
within('PLACEBO item parity',(it%2).astype(float))
g=df.groupby(['u','it'],sort=False); seen=g.cumcount().values; pclk=(g.clicked.cumsum().values-cl)
within('novelty: seen-not-clicked',((seen>0)&(pclk==0)).astype(float))
within('repeat: past-click in slate',(pclk>0).astype(float))
o=np.lexsort((t,it)); key=it[o].astype(np.int64)*10**11+t[o]
cs_c=np.r_[0,np.cumsum(cl[o])]; cs_b=np.r_[0,np.cumsum(base[o])]
for W,nm in ((6*3600,'6h'),(3600,'1h')):
    lo=np.searchsorted(key,key-W,'left'); hi=np.searchsorted(key,key,'left')
    tr=np.empty(len(df)); tr[o]=np.log((cs_c[hi]-cs_c[lo]+1)/((cs_b[hi]-cs_b[lo])*mrow[o]+1))
    within('trend-follower (%s recent clicks)'%nm,tr)
fs=np.full(I,10**12); np.minimum.at(fs,it,t); age=(t-fs[it])/3600.
within('new-item lover (age<24h, late items)',((age<24)&(fs[it]>t0+6*3600)).astype(float))
print('cluster: building embeddings',flush=True)
crow=cl==1
V=np.zeros((2,I,16),np.float32)
for gph in (0,1):
    s=crow&(half[u]==gph); Mx=csr_matrix((np.ones(s.sum(),np.float32),(u[s],it[s])),shape=(U,I))
    uu_,ss,vt=svds(Mx,k=16); V[gph]=(vt*ss[:,None]).T
    Mn=csr_matrix((np.ones(s.sum(),np.float32),(u[s],rng.permutation(it[s]))),shape=(U,I)); sn=svds(Mn,k=16,return_singular_vectors=False)
    print('  half %d top singular values real %s | item-shuffled %s'%(gph,np.round(np.sort(ss)[::-1][:6],2),np.round(np.sort(sn)[::-1][:6],2)))
evemb=np.zeros((nE,16),np.float32); ce=np.nonzero(clicked_ev)[0]; citem=np.zeros(nE,int); citem[ei[crow]]=it[crow]
evemb[ce]=V[1-half[ev_u[ce]],citem[ce]]
cum=np.cumsum(evemb,0,dtype=np.float64); cum_ex=np.vstack([np.zeros((1,16)),cum[:-1]]); cent=cum_ex-cum_ex[ufirst][ev_u]
vi=V[1-half[u],it].astype(np.float64); cr=cent[ei]
score=(vi*cr).sum(1)/(np.linalg.norm(vi,axis=1)*np.linalg.norm(cr,axis=1)+1e-9)
score[pclk>0]=0
within('cluster-loyal (SVD cos to past clicks)',score,restrict=(ev_k>=5))

print('\n===== 3. WITHIN-USER TIMING ARCHETYPES (which of the user events get clicks), k>=10 =====')
gap=np.r_[np.nan,np.diff(ev_t)].astype(float); gap[ufirst]=np.nan
prevc=np.r_[0,ev_c[:-1]]; prevc[ufirst]=0
late=ev_k>=10
userlevel('gap-sensitive (log gap)',np.log1p(gap),late)
userlevel('session-burst (prev event clicked)',prevc.astype(float),late)
userlevel('slate-size (small slate n<3)',(ev_n<3).astype(float),late)
userlevel('fatigue-slope (k/100 of clicked)',ev_k/100.,late)
hb=(((ev_t-t0)//3600)%24)//6
def hbres(per,cv):
    out=[]
    for p in (0,1):
        s=late&(per==p); O=np.zeros((U,4)); E=np.zeros((U,4)); np.add.at(O,(ev_u[s],hb[s]),cv[s]); np.add.at(E,(ev_u[s],hb[s]),PE[s])
        r=O.sum(1)/E.sum(1); res=O-E*r[:,None]; res[O.sum(1)==0]=np.nan; out.append(res)
    return out
A,B=hbres(PER_D,ev_c); vn=[]
sAl=late&(PER_D==0); r=np.bincount(ev_u[sAl],ev_c[sAl],U)/np.bincount(ev_u[sAl],PE[sAl],U)
for _ in range(NS):
    cv=(rng.random(nE)<PE*r[ev_u]).astype(float); vn.append(np.nanvar(hbres(PER_D,cv)[0]))
vn=np.array(vn)
stab('time-of-day (6h block residual)',A,B,'%.3f (null 1+-%.3f)'%(np.nanvar(A)/vn.mean(),vn.std()/vn.mean()))
hrate=np.bincount(hb[late],ev_c[late])/np.bincount(hb[late],PE[late]); print('  population O/E by 6h block (k>=10):',np.round(hrate,4))

print('\n===== 4. REPEATERS (re-shows of a past click) =====')
rs=np.nonzero(pclk>0)[0]; ru=u[rs]; rc=cl[rs]; rper=PER_D[ei[rs]]
print('re-shows %d, re-click rate %.4f ; by period A %.4f (n=%d) B %.4f (n=%d)'%(len(rs),rc.mean(),rc[rper==0].mean(),(rper==0).sum(),rc[rper==1].mean(),(rper==1).sum()))
nr=np.bincount(ru,minlength=U); kr=np.bincount(ru,rc,U); pbar=rc.mean()
multi=nr>=2; chi=lambda kk: (((kk-nr*pbar)**2)[multi]/(nr*pbar*(1-pbar))[multi]).mean()
cn=np.array([chi(np.bincount(ru,rng.permutation(rc),U)) for _ in range(200)])
dr='%.3f (perm-null %.3f+-%.3f), users>=2 re-shows=%d'%(chi(kr),cn.mean(),cn.std(),multi.sum())
def rrate(per):
    out=[]
    for p in (0,1):
        s=per==p; n=np.bincount(ru[s],minlength=U).astype(float); n[n==0]=np.nan; out.append(np.bincount(ru[s],rc[s],U)/n)
    return out
A,B=rrate(rper); stab('repeater: re-click rate (d0-1 -> d2)',A,B,dr)
ordr=pd.Series(ru).groupby(ru).cumcount().values%2
A,B=rrate(ordr); stab('repeater: re-click (alternate re-shows)',A,B,dr)
q=pd.qcut(pd.Series(cA[ru]),4,duplicates='drop'); print('re-click rate by clicky(d0-1 O/E) quartile of re-show rows:'); print(pd.DataFrame({'q':q.values,'c':rc}).groupby('q',observed=True).c.agg(['mean','size']))
s_=pd.Series(np.where(clicked_ev,citem,np.nan)); grp=pd.Series(ev_u)
lc=s_.groupby(grp).transform(lambda z: z.shift().ffill()).fillna(-1).values.astype(int)
isrecent=(it[rs]==lc[ei[rs]])
for nm,s in (('most-recent past click',isrecent),('older past click',~isrecent)):
    su=np.bincount(ru[s],rc[s],U); n=np.bincount(ru[s],minlength=U); b=[(su*w).sum()/(n*w).sum() for w in (np.bincount(rng.integers(0,U,U),minlength=U) for _ in range(NB))]
    print('  re-click rate %-24s %.4f +- %.4f (n=%d)'%(nm,su.sum()/n.sum(),np.std(b),n.sum()))

np.savez('state.npz',cA=cA,cB=cB,OA=OA,EA=EA,OB=OB,EB=EB,OE_=OE_,EE_=EE_,OL_=OL_,EL_=EL_,half=half,p0=p0,mrow=mrow)
print('\n===== SUMMARY TABLE =====')
for o in RES:
    if 'se' not in o: print('%-42s n=%d too few'%(o['name'],o['n'])); continue
    oe_=o.get('oe')
    print('%-42s | disp %s | pop %s | r=%+.4f+-%.4f | partial %+.4f+-%.4f | shuf %+.4f | halves %+.4f/%+.4f | odd-even %s | n=%d | %s'%(o['name'],o['disp'],o['pop'],o['r'],o['se'],o['pr'],o['pse'],o['shuf'],o['h0'],o['h1'],('%+.4f+-%.4f'%oe_) if oe_ else '-',o['n'],'PASS' if o['ok'] and o['okp'] else ('raw-only' if o['ok'] else 'FAIL')))
print('elapsed %.0fs'%(time.time()-T0))
