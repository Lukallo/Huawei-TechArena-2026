import numpy as np, pandas as pd, hashlib
from scipy.stats import rankdata
rng=np.random.default_rng(2); NB=200
df=pd.read_parquet('fb.parquet').sort_values(['u','timestamp','e','pos'],kind='stable').reset_index(drop=True)
U=int(df.u.max())+1; I=int(df.it.max())+1
uid=df.drop_duplicates('u').set_index('u').user_id.sort_index().values
half=np.array([int(hashlib.md5(s.encode()).hexdigest(),16)%2 for s in uid])
u=df.u.values; it=df.it.values; cl=df.clicked.values.astype(float); t=df.timestamp.values; t0=t.min()
newe=(df.e.values[1:]!=df.e.values[:-1]); ei=np.r_[0,np.cumsum(newe)]; nE=ei[-1]+1
first=np.r_[0,np.nonzero(newe)[0]+1]; slot=np.arange(len(df))-first[ei]
ev_u=u[first]; ev_t=t[first]; ev_day=(ev_t-t0)//86400
ufirst=np.r_[0,np.nonzero(ev_u[1:]!=ev_u[:-1])[0]+1]; ev_k=np.arange(nE)-ufirst[ev_u]; k=ev_k[ei]
gk=np.bincount(k,cl)/np.bincount(k); base=gk[k]
m=np.zeros((2,I)); a=10.
for g in (0,1):
    s=half[u]==g; m[g]=(np.bincount(it[s],cl[s],I)+a)/(np.bincount(it[s],base[s],I)+a)
mrow=m[1-half[u],it]; lm=np.log(mrow); p0=base*mrow
P=np.zeros((nE,3)); P[ei,slot]=p0; C=np.zeros((nE,3)); C[ei,slot]=cl; M=np.zeros((nE,3),bool); M[ei,slot]=True
PE=P.sum(1); ev_c=C.sum(1); cs=C.argmax(1); ar=np.arange(nE); clicked_ev=ev_c==1
PER=(ev_day>=2).astype(int); rowB=PER[ei]==1
def sp(x,y): return np.corrcoef(rankdata(x),rankdata(y))[0,1]
def boot(f,idx,nb=NB):
    r=f(idx); b=[f(idx[rng.integers(0,len(idx),len(idx))]) for _ in range(nb)]; return r,np.std(b)
def pcf(x,y,z):
    def f(i):
        Zr=np.column_stack([np.ones(len(i))]+[rankdata(q[i]) for q in z]); xr=rankdata(x[i]); yr=rankdata(y[i])
        return np.corrcoef(xr-Zr@np.linalg.lstsq(Zr,xr,rcond=None)[0],yr-Zr@np.linalg.lstsq(Zr,yr,rcond=None)[0])[0,1]
    return f
X=np.zeros((nE,3)); X[ei,slot]=lm; Xn=np.where(M,X,np.nan); sd_e=np.nanstd(Xn,1)
Ex=(P*X).sum(1)/PE; dev=X[ar,cs]-Ex
def us(val,mask):
    n=np.bincount(ev_u[mask],minlength=U).astype(float); n[n==0]=np.nan; return np.bincount(ev_u[mask],val[mask],U)/n
A=us(dev,clicked_ev&(PER==0)); B=us(dev,clicked_ev&(PER==1))
sdA=us(sd_e,PER==0); sdB=us(sd_e,PER==1)
sdAc=us(sd_e,clicked_ev&(PER==0)); sdBc=us(sd_e,clicked_ev&(PER==1))   # spread of the CLICKED slates themselves
idx=np.nonzero(np.isfinite(A)&np.isfinite(B))[0]
print('pop-follower r (again)            %+.4f +- %.4f'%boot(lambda i: sp(A[i],B[i]),idx))
print('  partial on user mean slate-sd (A,B)            %+.4f +- %.4f'%boot(pcf(A,B,[sdA,sdB]),idx,100))
print('  partial on sd of the clicked slates (A,B)      %+.4f +- %.4f'%boot(pcf(A,B,[sdAc,sdBc,sdA,sdB]),idx,100))
print('corr(popfollow A-stat, user slate-sd A) %+.4f ; corr(B-stat, slate-sd B) %+.4f'%(sp(A[idx],sdA[idx]),sp(B[idx],sdB[idx])))
# why is slate spread user-stable?  -> exposure personalisation checks
allu=np.arange(U)
print('user mean slate-sd(log m) A vs B          r=%+.4f +- %.4f'%boot(lambda i: sp(sdA[i],sdB[i]),allu))
for g in (0,1):
    ii=np.nonzero(half==g)[0]; print('   half %d r=%+.4f'%(g,sp(sdA[ii],sdB[ii])))
def ur(val,mask):
    n=np.bincount(u[mask],minlength=U).astype(float); return np.bincount(u[mask],val[mask],U)/n
q=np.quantile(lm,[0.1,0.9])
for nm,v in (('share shown in top m decile',(lm>=q[1]).astype(float)),('share shown in bottom m decile',(lm<=q[0]).astype(float)),('mean |log m|',np.abs(lm)),('mean log m',lm)):
    a_=ur(v,~rowB); b_=ur(v,rowB); print('exposure: %-32s A vs B r=%+.4f +- %.4f'%((nm,)+boot(lambda i: sp(a_[i],b_[i]),allu)))
# item shows count (exposure frequency) -- do some users see rarer items?
nshow=np.bincount(it,minlength=I).astype(float); ls=np.log(nshow[it])
a_=ur(ls,~rowB); b_=ur(ls,rowB); print('exposure: mean log(item total shows)        A vs B r=%+.4f +- %.4f'%boot(lambda i: sp(a_[i],b_[i]),allu))
print('corr(item log shows, |log m| other half) = %.3f ; items with <800 shows: %d of %d ; quantiles of shows %s'%(np.corrcoef(np.log(nshow),np.abs(np.log(m[0])))[0,1],(nshow<800).sum(),I,np.quantile(nshow,[0,.01,.1,.5,.9,1])))
# repeats: observed vs expected under frequency-proportional sampling
f=nshow/nshow.sum(); nu=np.bincount(u,minlength=U); distinct=df.groupby('u').it.nunique().values
exp_rep=(nu*(nu-1)/2*(f**2).sum()).mean()
print('repeat item shows per user: observed %.2f, expected under frequency-proportional independent sampling %.2f'%((nu-distinct).mean(),exp_rep))
# cross-period: items shown to the user in B that were also shown in A
dfa=df[['u','it']][~rowB].drop_duplicates(); dfb=df[['u','it']][rowB].drop_duplicates()
ov=dfa.merge(dfb,on=['u','it']).groupby('u').size().reindex(range(U),fill_value=0).values
na=dfa.groupby('u').size().values; nb=dfb.groupby('u').size().values
print('A-and-B shown-item overlap per user: observed %.3f +- %.3f ; expected (freq-proportional) %.3f'%(ov.mean(),ov.std()/np.sqrt(U),(na*nb*(f**2).sum()*I/I).mean() if True else 0))
# does overlap excess depend on clicks? share of overlap items that were clicked in A
clkA=df[(~rowB)&(df.clicked==1)][['u','it']].drop_duplicates();
nclk=len(clkA); reshown=clkA.merge(dfb,on=['u','it']).shape[0]
print('P(item re-shown on day 2 | clicked on d0-1) = %.4f ; P(re-shown | shown not clicked) = %.4f'%(reshown/nclk,(ov.sum()-reshown)/(len(dfa)-nclk)))
