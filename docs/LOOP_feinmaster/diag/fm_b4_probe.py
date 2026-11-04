"""fm-bomb-4 probe: do click histories reveal events/clicks that are NOT in train.csv (hidden events)?
Label-free on eval; train labels only used to match history clicks to train click rows."""
import numpy as np, time
t=time.time()
T0=1737331200; C7=T0+7*86400
E=np.load('data/eval.npz'); T=np.load('data/train.npz')
eh=E['h_ts']; print('eval hist clicks >= C7:',int((eh>=C7).sum()), flush=True)
rc=T['r_click'].astype(bool); ev=T['r_ev'][rc]
key=lambda u,i,ts: (u.astype(np.int64)*200000+i.astype(np.int64))*2000000+(ts-T0)//60
ck=np.unique(key(T['r_user'][rc],T['r_item'][rc],T['e_ts'][ev]))
print('train clicks',len(ck),time.time()-t,flush=True)
# eval history clicks inside train window
L=np.diff(E['h_off']); hu=np.repeat(E['e_user'],L)
m=eh>=T0
k=key(hu[m],E['h_item'][m],eh[m]); hit=np.isin(k,ck)
print('eval hist clicks in train window',m.sum(),'matched to train click rows',hit.mean())
# distinct (user,item,ts) in eval hist window
uk=np.unique(k); print('distinct',len(uk),'matched distinct',np.isin(uk,ck).mean())
# train histories: same check for clicks in [T0, event)
L=np.diff(T['h_off']); hu=np.repeat(T['e_user'],L); th=T['h_ts']
m=th>=T0; k=np.unique(key(hu[m],T['h_item'][m],th[m]))
print('train hist distinct clicks in window',len(k),'matched',np.isin(k,ck).mean())
print('train clicks appearing in some history', np.isin(ck,k).mean(), time.time()-t)
