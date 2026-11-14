import numpy as np, sys
sys.path.insert(0, __file__.rsplit('/',1)[0]); from common import *
d = load(); e,u,t,i,y,p = (d[k] for k in 'eutiyp'); rng=np.random.default_rng(0)
nE=d['n_ev']; cut=int(nE*0.8); tr = e<cut; te=~tr
has = np.bincount(e, weights=y, minlength=nE)>0
tec = te & has[e]
print('test clicked events', len(np.unique(e[tec])), 'cut time', t[tr].max())
ev_u = np.zeros(nE,int); ev_u[e]=u
def ctr(mask, pn):
    imp=np.bincount(i[mask],minlength=d['n_i']); clk=np.bincount(i[mask],weights=y[mask],minlength=d['n_i']); g=clk.sum()/imp.sum()
    return (clk+pn*g)/(imp+pn), imp, clk
for pn in (1,5,10,20,50):
    c,imp,clk = ctr(tr,pn); ee,h = slate_acc_per_event(c[i[tec]], e[tec], y[tec], rng)
    print('pn',pn,'slate_acc %.4f +- %.4f'%(h.mean(), boot_se(h, ev_u[ee])))
# learning curve: fraction of train data (most recent)
for fr in (0.25,0.5,0.75,1.0):
    m = tr & (e>=cut*(1-fr)); c,_,_=ctr(m,10); ee,h = slate_acc_per_event(c[i[tec]], e[tec], y[tec], rng); print('recent frac',fr,'%.4f'%h.mean())
c,imp,clk=ctr(tr,10)
print('imp per item train: ', np.percentile(imp,[0,10,50,90,99,100]), 'unseen items in test rows', (imp[i[te]]==0).mean())
# impression vs ctr relation
import pandas as pd
q=pd.qcut(imp[imp>0],10,duplicates='drop'); print(pd.Series(clk[imp>0]/imp[imp>0]).groupby(q).mean().round(3))
# test acc by item imp of clicked item; by user event index
ne=np.bincount(e,minlength=nE)
# user event index
first_row=np.r_[True,e[1:]!=e[:-1]]; eu=u[first_row]; 
idx=np.zeros(nE,int); cnt={}
for k,uu in enumerate(eu): idx[k]=cnt.get(uu,0); cnt[uu]=idx[k]+1
ee,h = slate_acc_per_event(c[i[tec]], e[tec], y[tec], rng)
print(pd.Series(h).groupby(pd.cut(idx[ee],[-1,2,5,9,14,19])).agg(['mean','size']))
# per-user repeats: same item shown again to same user?
key=u*10**6+i; o=np.argsort(key,kind='stable'); ks=key[o]; dup=np.r_[False,ks[1:]==ks[:-1]]
print('share of impressions that are repeat (user,item):', dup.mean())
yo=y[o]; prev=np.r_[0,yo[:-1]]
print('repeat imp: p(click)=%.3f n=%d ; prev clicked -> %.3f (n=%d); prev not -> %.3f (n=%d); overall %.3f'%(yo[dup].mean(),dup.sum(), yo[dup&(prev==1)].mean(),(dup&(prev==1)).sum(), yo[dup&(prev==0)].mean(),(dup&(prev==0)).sum(), y.mean()))
# slate mates: correlation of imp counts between slate-mates
three = ne[e]==3
I3=i[three].reshape(-1,3); print('corr log imp pos0-pos1', np.corrcoef(np.log(imp[I3[:,0]]+1),np.log(imp[I3[:,1]]+1))[0,1], 'mean log imp by pos', [np.log(imp[I3[:,k]]+1).mean().round(3) for k in range(3)])
allc,_,_=ctr(np.ones(len(e),bool),10)
print('corr ctr slate-mates', np.corrcoef(allc[I3[:,0]],allc[I3[:,1]])[0,1])
# user gaps
print('events per user per day'); 
