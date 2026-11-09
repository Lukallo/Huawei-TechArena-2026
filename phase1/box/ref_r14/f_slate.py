import numpy as np, pandas as pd
TMP='C:/Users/luka/.claude/jobs/45ccc8eb/tmp/'
S=np.load(TMP+'S.npy'); V2=np.load(TMP+'V_exp.npy')
l20=np.load(TMP+'explab20.npy'); l40=np.load(TMP+'explab40.npy')
for nm in ['tr','va']:
    evs=np.load(TMP+('tr_ev.npy' if nm=='tr' else 'va_ev.npy')); It=S[evs]
    out={}
    for K,l in [(20,l20),(40,l40)]:
        L=l[It]; out[f'same{K}']=((L[:,:,None]==L[:,None,:]).sum(2)-1)
    E=V2[It]; tot=E.sum(1,keepdims=True); loo=(tot-E)/9
    s=np.einsum('ejk,ejk->ej',E,loo); out['slate_sim']=s; out['slate_sim_r']=s.argsort(1).argsort(1)
    pd.DataFrame({k:v.ravel().astype(np.float32) for k,v in out.items()}).to_pickle(TMP+f'{nm}_slate.pkl')
