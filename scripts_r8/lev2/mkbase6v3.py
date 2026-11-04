# d6 base v3: member weights by NNLS of probit-rank(P5_va) on probit-rank of the val twins (X_c4) of the 15 members that exist at C6.
import json, numpy as np, os
from scipy.optimize import nnls
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
d='data/r8/d6/'; pr=lambda a: norm.ppf((rankdata(a)-.5)/len(a)); zs=lambda a:(a-a.mean())/a.std()
cols=json.load(open(d+'box3_r170_X_columns.json'))['columns']; X=np.load(d+'box3_r170_X_c4.npy', mmap_mode='r'); print(X.shape)
z=np.load('data/r8/pool_r6_rg.npz'); y=z['y_va']; p5=np.load('data/r8/box2_PROBE_P5_va.npy'); t=pr(p5)
c6={'rgxg6':'box1_rgxg6_d6.npy','box3_i2c_r18gb1_g6s4':'box3_i2c_r18gb1_g6s4_d6.npy','rglgb':'box2_rglgb_c6_va.npy','rggen':'box2_rggen_c6_va.npy',
    'box4_k24g6':'box4_k24g6_d6_va.npy','box3_mnlx_g6s01':'box3_mnlx_g6s01_d6_va.npy','box4_mnlx_g6s23s4':'box4_mnlx_g6s23s4_d6_va.npy','box6_mnlx_g6k20s23':'box6_mnlx_g6k20s23_c6_va.npy',
    'box5_mnlx_g6s01_k16':'box5_mnlx_g6s01_k16_c6_va.npy','box5_r18_k20g6':'box5_r18_k20g6_c6_va.npy','box5_r18j40dk16s4':'box5_r18j40dk16s4_c6_va.npy','box6_j26k20a':'box6_j26k20a_c6_va.npy',
    'box6_j26k24r18gs4':'box6_j26k24r18gs4_c6_va.npy','box6_r84s4':'box6_r84s4_c6_va.npy'}
names=[c for c in cols if c in c6]; print(len(names), [c for c in c6 if c not in cols])
A=np.column_stack([pr(np.nan_to_num(np.asarray(X[:,cols.index(c)],float))) for c in names])
# also the full-29 NNLS for reference
Af=np.column_stack([pr(np.nan_to_num(np.asarray(X[:,j],float))) for j in range(len(cols))])
wf,_=nnls(Af,t); print('full29 R2',1-((Af@wf-t)**2).mean()/t.var(), {cols[j]:round(wf[j],3) for j in np.argsort(-wf)[:10]})
w,_=nnls(A,t); fit=A@w; print('15 R2',1-((fit-t)**2).mean()/t.var(),'AUC fit',roc_auc_score(y,fit),'P5',roc_auc_score(y,p5)); print({names[j]:round(w[j],3) for j in np.argsort(-w)})
y6=np.load(d+'box5_d6_y.npy'); B=sum(w[j]*pr(np.load(d+c6[n]).astype(float)) for j,n in enumerate(names))
r=np.load(d+'box5_d6_rows.npy'); mr=np.load(d+'magpie_frame_c6_rows.npy'); pos={v:i for i,v in enumerate(mr)}; ix=np.array([pos[v] for v in r])
f24=zs(np.load(d+'magpie_frame_c6_f24.npy').astype(float)[ix]); r102=zs(np.load(d+'magpie_frame_c6_r102.npy').astype(float)[ix]); w6b=zs(np.load(d+'wolf_w6b_d6.npy').astype(float))
ev=np.load(d+'lev2_d6_ev.npy'); zr=pr(np.load(d+'box5_r95clogit_c6_va.npy').astype(float)); ue,inv=np.unique(ev,return_inverse=True); m=(np.bincount(inv,weights=zr)/np.bincount(inv))[inv]
s=zs(B)+0.07*f24+0.02*r102+0.034*w6b+0.147*m+0.059*(zr-m)
print('v3 members',roc_auc_score(y6,B),'v3 full',roc_auc_score(y6,s)); np.save(d+'lev2_d6base_v3.npy',s.astype(np.float32))
