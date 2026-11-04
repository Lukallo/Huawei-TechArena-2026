"""Event-level click-propensity features (does this event get ANY click?). Causal: only prior events of the user.
Builds features for all train events + eval events -> fe3/evfeat.npz"""
import numpy as np
t=np.load('data/train.npz'); e=np.load('data/eval.npz')
NT=len(t['e_ts']); NE=len(e['e_ts'])
ts=np.r_[t['e_ts'],e['e_ts']]; us=np.r_[t['e_user'],e['e_user']]
off=np.r_[t['h_off'][:-1],t['h_off'][-1]+e['h_off']]; hts=np.r_[t['h_ts'],e['h_ts']]; hit=np.r_[t['h_item'],e['h_item']]
r_ev=np.r_[t['r_ev'],e['r_ev']+NT]; r_it=np.r_[t['r_item'],e['r_item']]; r_y=np.r_[t['r_click'],np.zeros(len(e['r_ev']),np.int8)]
N=NT+NE; F={}
hl=np.diff(off); F['hlen']=hl
last=np.where(hl>0,hts[np.maximum(off[1:]-1,0)],0); first=np.where(hl>0,hts[np.minimum(off[:-1],len(hts)-1)],0)
F['lastgap']=np.where(hl>0,(ts-last)/3600.,np.nan); F['span']=np.where(hl>1,(last-first)/3600.,np.nan)
F['rate']=np.where(hl>1,(hl-1)/np.maximum(last-first,60)*3600,np.nan)
hev=np.repeat(np.arange(N),hl); age=(ts[hev]-hts)
for h in (1,6,24,72): F[f'h{h}']=np.bincount(hev,age<h*3600,minlength=N)
# distinct ratio in history
F['hour']=(ts%86400)/3600.; F['dow']=((ts//86400)+3)%7
# prior events per user
o=np.lexsort((np.arange(N),us)); uo=us[o]; newu=np.r_[True,uo[1:]!=uo[:-1]]
grp=np.cumsum(newu)-1; start=np.flatnonzero(newu)[grp]; k=np.arange(N)-start
eclick=np.bincount(r_ev,r_y,minlength=N).astype(float)
F['nprior']=np.empty(N); F['nprior'][o]=k
cc=np.cumsum(eclick[o]); cprev=cc-eclick[o]; cstart=(cc-eclick[o])[start]
pc=cprev-cstart; F['pclick']=np.empty(N); F['pclick'][o]=pc
F['pctr']=(F['pclick']+0.63*3)/(F['nprior']+3)
tso=ts[o]; gap=np.r_[np.nan,np.diff(tso)/3600.]; gap[newu]=np.nan; F['pgap']=np.empty(N); F['pgap'][o]=gap
pcl=np.r_[np.nan,eclick[o][:-1]]; pcl[newu]=np.nan; F['pcl']=np.empty(N); F['pcl'][o]=pcl
pcl2=np.r_[np.nan,np.nan,eclick[o][:-2]]; pcl2[newu]=np.nan; pcl2[np.r_[False,newu[:-1]]]=np.nan; F['pcl2']=np.empty(N); F['pcl2'][o]=pcl2
# events/clicks of user in last 24h: searchsorted within user via global key
key=uo.astype(np.int64)*10**10+tso
for h in (1,24):
    j=np.searchsorted(key,key-h*3600,side='left'); x=np.empty(N); x[o]=np.arange(N)-j; F[f'ne{h}']=x
    x=np.empty(N); x[o]=cprev-np.r_[0,cc][j]; F[f'nc{h}']=x
# hist clicks vs prior train clicks: warm-up count
F['warm']=F['hlen']-np.minimum(F['pclick'],20)
# slate features: items in history; previously impressed to the user
rl=np.arange(len(r_ev))
hk=np.unique(hev.astype(np.int64)*2**25+hit); rk=r_ev.astype(np.int64)*2**25+r_it
inh=np.isin(rk,hk); F['s_inh']=np.bincount(r_ev,inh,minlength=N)
lastit=np.where(hl>0,hit[np.maximum(off[1:]-1,0)],-1); F['s_last']=np.bincount(r_ev,r_it==lastit[r_ev],minlength=N)
ru=us[r_ev]; ok=np.lexsort((ts[r_ev],r_it,ru)); a=ru[ok].astype(np.int64)*2**25+r_it[ok]
nw=np.r_[True,a[1:]!=a[:-1]]; g=np.cumsum(nw)-1; st=np.flatnonzero(nw)[g]
seen=np.empty(len(r_ev)); seen[ok]=np.arange(len(r_ev))-st
yc=np.cumsum(r_y[ok]); clk=np.empty(len(r_ev)); clk[ok]=yc-r_y[ok]-(yc-r_y[ok])[st]
# same-timestamp duplicates impossible per user? ignore
F['s_seen']=np.bincount(r_ev,seen>0,minlength=N); F['s_seenclk']=np.bincount(r_ev,clk>0,minlength=N)
F['s_seenn']=np.bincount(r_ev,seen,minlength=N)
np.savez('fe3/evfeat.npz',names=np.array(list(F)),X=np.stack([np.asarray(v,float) for v in F.values()],1).astype(np.float32),ts=ts,eclick=eclick,NT=NT)
np.savez('fe3/rowfeat.npz',seen=seen.astype(np.float32),clk=clk.astype(np.float32),inh=inh)
print('ok',list(F))
