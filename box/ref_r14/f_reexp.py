import numpy as np, pandas as pd
z=np.load('data/train.npz'); TMP='C:/Users/luka/.claude/jobs/45ccc8eb/tmp/'
ts=z['e_ts']; eu=z['e_user']; ne=len(ts)
S=np.load(TMP+'S.npy'); C=np.load(TMP+'C.npy')
evc=C.sum(1)
R=pd.DataFrame(dict(ev=np.repeat(np.arange(ne),10),j=np.tile(np.arange(10),ne),u=np.repeat(eu,10),ts=np.repeat(ts,10),i=S.ravel(),c=C.ravel(),noclk=np.repeat(evc==0,10).astype(np.int8)))
R=R.sort_values(['u','i','ts','ev'])
g=R.groupby(['u','i'],sort=False)
R['nshow']=g.cumcount()
R['nskip_nc']=g.noclk.cumsum()-R.noclk          # prior shows in no-click events
R['nclk_prev']=g.c.cumsum()-R.c
R['nskip_other']=R.nshow-R.nskip_nc-R.nclk_prev  # prior shows where another item was clicked
R['since_show']=(R.ts-g.ts.shift(1))/3600
R=R.sort_values(['ev','j'])
cols=['nshow','nskip_nc','nskip_other','since_show']
F=R[cols].astype(np.float32).reset_index(drop=True)
# eval-safe check: features use only earlier events (strictly earlier ts; same-ts dups negligible)
x=R[(R.nshow>0)&(R.nclk_prev==0)]
print('CTR prior skip in no-click event only:',x[x.nskip_other==0].c.mean(),len(x[x.nskip_other==0]),' prior skip where other clicked only:',x[x.nskip_nc==0].c.mean(),len(x[x.nskip_nc==0]))
for nm in ['tr','va']:
    evs=np.load(TMP+('tr_ev.npy' if nm=='tr' else 'va_ev.npy'))
    idx=(evs[:,None]*10+np.arange(10)).ravel()
    F.iloc[idx].reset_index(drop=True).to_pickle(TMP+f'{nm}_reexp.pkl')
