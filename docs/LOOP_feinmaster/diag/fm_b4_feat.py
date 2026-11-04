"""fm-bomb-4: label-free repeat / exposure / activity features for the C4 val pool rows (leak-free: train events < C4,
own slate, own history h_ts < event). Saved to data/fm_b4_feat_va.npz (pool va_rowidx order)."""
import numpy as np, time
t=time.time(); T0=1737331200; C4=T0+4*86400
T=dict(np.load('data/train.npz')); z=np.load('/home/reddy/fm_pool/pool_r6_rg.npz'); ri=z['va_rowidx']
NI=int(np.load('data/meta.npz')['n_items'])+2
eu=T['e_user']; ets=T['e_ts']; off=T['h_off']; L=np.diff(off)
rev=T['r_ev']; ru=T['r_user'].astype(np.int64); rit=T['r_item'].astype(np.int64); y=T['r_click']; rt=ets[rev]
pre=rt<C4
# click log known at C4: train clicks < C4 + all history entries with h_ts < C4 of events < C4 + own history of val events
tev=rev[ri][::10]; vu=eu[tev]
hu=np.repeat(eu,L).astype(np.int64); hev=np.repeat(np.arange(len(eu)),L)
hm=(ets[hev]<C4)|np.isin(hev,tev)
kk=np.concatenate([hu[hm]*NI+T['h_item'][hm], ru[pre&(y==1)]*NI+rit[pre&(y==1)]])
tt=np.concatenate([T['h_ts'][hm], rt[pre&(y==1)]])
o=np.lexsort((tt,kk)); kk,tt=kk[o],tt[o]
u_=np.r_[True,kk[1:]!=kk[:-1]]|np.r_[True,tt[1:]!=tt[:-1]]; kk,tt=kk[u_],tt[u_]   # dedupe same click
key=ru[ri]*NI+rit[ri]; et=rt[ri]
lo=np.searchsorted(kk,key,'left'); hi=np.searchsorted(kk,key,'right')
nclk=(hi-lo).astype(np.float32)
lastc=np.where(hi>lo,tt[np.maximum(hi-1,0)],0); age_c=np.where(hi>lo,(et-lastc)/3600.,-1)
# shows of item to user before C4
sk=ru[pre]*NI+rit[pre]; st=rt[pre]; o=np.lexsort((st,sk)); sk,st=sk[o],st[o]
lo2=np.searchsorted(sk,key,'left'); hi2=np.searchsorted(sk,key,'right'); nshow=(hi2-lo2).astype(np.float32)
# shows after last click
csum=np.zeros(len(key),np.float32)
for i in np.flatnonzero(nshow>0):
    s=st[lo2[i]:hi2[i]]; csum[i]=(s>(lastc[i] if nclk[i]>0 else -1)).sum()
# item / user counts before C4
icnt=np.bincount(rit[pre],minlength=NI)[rit[ri]]; iclk=np.bincount(rit[pre],weights=y[pre],minlength=NI)[rit[ri]]
NU=int(eu.max())+2
uimp=np.bincount(ru[pre],minlength=NU)[ru[ri]]; uclk=np.bincount(ru[pre],weights=y[pre],minlength=NU)[ru[ri]]
# user's last event before C4
pe=ets<C4; lastev=np.zeros(NU,np.int64); np.maximum.at(lastev,eu[pe],ets[pe])
gap=np.where(lastev[ru[ri]]>0,(et-lastev[ru[ri]])/3600.,-1)
hl=L[rev[ri]].astype(np.float32)
lastclk_any=np.array([T['h_ts'][off[e+1]-1] if L[e]>0 else 0 for e in tev]); lca=np.repeat(np.where(lastclk_any>0,(rt[ri][::10]-lastclk_any)/3600.,-1),10)
F=dict(nclk=nclk,age_c=age_c,nshow=nshow,show_since=csum,icnt=icnt,iclk=iclk,uimp=uimp,uclk=uclk,gap=gap,hl=hl,lastclk_age=lca,dh=(et-C4)/3600.,tb=T['e_tb'][rev[ri]].astype(float),dt=T['e_dt'][rev[ri]].astype(float))
np.savez('data/fm_b4_feat_va.npz',**{k:np.asarray(v,np.float32) for k,v in F.items()})
yv=z['y_va']
print('repeat rows share',(nclk>0).mean(),'ctr',yv[nclk>0].mean(),' nonrep ctr',yv[nclk==0].mean(),'time',time.time()-t)
