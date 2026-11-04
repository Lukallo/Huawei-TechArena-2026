import numpy as np
t=np.load('data/train.npz'); N=len(t['e_ts'])
hl=np.diff(t['h_off']); hev=np.repeat(np.arange(N),hl); hit=t['h_item']; hts=t['h_ts']
htb=(hts%86400)//21600; hdt=(((hts//86400)+3)%7>=5).astype(int)
etb=t['e_tb'][hev]; edt=t['e_dt'][hev]
print('check dt def', np.mean(hdt[hts==t['e_ts'][hev]]==edt[hts==t['e_ts'][hev]]) if (hts==t['e_ts'][hev]).any() else 'na')
S=2**25
def keyset(m): return np.unique(hev[m].astype(np.int64)*S+hit[m])
same=keyset(htb==etb); diff=keyset(htb!=etb); sdt=keyset(hdt==edt); ddt=keyset(hdt!=edt)
rk=t['r_ev'].astype(np.int64)*S+t['r_item']; y=t['r_click']
a=np.isin(rk,same); b=np.isin(rk,diff)
for i in (0,1):
  for j in (0,1):
    m=(a==i)&(b==j); print('sameTB',i,'diffTB',j,'n',m.sum(),'ctr',y[m].mean().round(4))
a=np.isin(rk,sdt); b=np.isin(rk,ddt)
for i in (0,1):
  for j in (0,1):
    m=(a==i)&(b==j); print('sameDT',i,'diffDT',j,'n',m.sum(),'ctr',y[m].mean().round(4))
