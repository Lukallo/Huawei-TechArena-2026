import numpy as np, glob
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
d='data/r8/d6/'
r=np.load(d+'box5_d6_rows.npy'); y=np.load(d+'box5_d6_y.npy')
T=np.load('data/train.npz'); ev=T['r_ev'][r]
pr=lambda a: norm.ppf((rankdata(a)-.5)/len(a))
mem=[f for f in sorted(glob.glob(d+'*.npy')) if any(k in f for k in ('_c6_va','_d6_va','rgxg6_d6','i2c_r18gb1'))]
print(len(mem)); M=np.array([pr(np.load(f).astype(float)) for f in mem])
C=np.corrcoef(M); print('mean corr', C[np.triu_indices(len(mem),1)].mean().round(3))
base=M.mean(0); print('eq mean', roc_auc_score(y,base))
mr=np.load(d+'magpie_frame_c6_rows.npy'); pos={v:i for i,v in enumerate(mr)}; ix=np.array([pos[v] for v in r])
z=lambda a:(a-a.mean())/a.std()
f24=z(np.load(d+'magpie_frame_c6_f24.npy').astype(float)[ix]); r102=z(np.load(d+'magpie_frame_c6_r102.npy').astype(float)[ix]); w6b=z(np.load(d+'wolf_w6b_d6.npy').astype(float))
print('f24',roc_auc_score(y,f24),'r102',roc_auc_score(y,r102))
b=z(base)
for g in (0,0.035,0.07,0.1):
    s=b+g*f24+0.02*r102+0.034*w6b*(g>0); print(g, round(roc_auc_score(y,s),5))
s=b+0.07*f24+0.02*r102+0.034*w6b
np.save(d+'lev2_d6base.npy', s.astype(np.float32)); np.save(d+'lev2_d6_ev.npy', ev)
print('saved', roc_auc_score(y,s), 'corr box5base', np.corrcoef(s,pr(np.load(d+'box5_d6_base_va.npy')))[0,1])
# v2: add P5's r95 terms (0.147 m + 0.059 (z - m), z = probit-rank r95clogit, m = its event mean)
zr=pr(np.load(d+'box5_r95clogit_c6_va.npy').astype(float)); ue,inv=np.unique(ev,return_inverse=True); m=(np.bincount(inv,weights=zr)/np.bincount(inv))[inv]
s2=s+0.147*m+0.059*(zr-m); print('v2',roc_auc_score(y,s2))
for a,bb in ((0.1,0.04),(0.2,0.08),(0.3,0.1)): print(a,bb,round(roc_auc_score(y,s+a*m+bb*(zr-m)),5))
np.save(d+'lev2_d6base_v2.npy', s2.astype(np.float32))
