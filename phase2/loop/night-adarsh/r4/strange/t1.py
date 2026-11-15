import sys; sys.path.insert(0,'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
import numpy as np, pandas as pd
from replay import R, metrics, scores
pd.set_option('display.width',250)
print(R.columns.tolist(), len(R))
R['ck']=R.clicked.astype(int)
print('click rate by n_slate\n', R.groupby('n_slate').ck.agg(['mean','size']).round(3).head(10))
print('click rate by seg\n', R.groupby('seg').ck.agg(['mean','size']).round(3))
C=pd.read_pickle('C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/ceil_r2.pkl')
print(type(C)); 
try: print(C.head(2) if hasattr(C,'head') else list(C.items())[:1])
except Exception as e: print(e)
# attenuation: on clicked rows, q diff vs realised diff
def att(a,b):
    wa,qa=scores(R[a].values); wb,qb=scores(R[b].values); ck=R.clicked.values; d=(R[a]!=R[b]).values
    m=ck&d
    return dict(pair=a+' vs '+b, differ=int(d.sum()), differ_clicked=int(m.sum()), ckrate_differ=ck[d].mean(), ckrate_same=ck[~d].mean(),
      real_d_on_differ=(wa-wb)[m].mean()*100, q_d_on_differ_clicked=(qa-qb)[m].mean()*100, q_d_on_differ_all=(qa-qb)[d].mean()*100,
      onslate_a=np.mean([i in s for i,s in zip(R[a][d],R.slate[d])]), onslate_b=np.mean([i in s for i,s in zip(R[b][d],R.slate[d])]))
print(pd.DataFrame([att('p_e36','p_r3'),att('p_r3_alt','p_r3'),att('p_r3','p_nu'),att('p_nu','p_m2'),att('p_m2','p_r2ad'),att('p_r3','p_r2ad')]).round(3).T.to_string())
# calibration of q on clicked rows for each pick
for k in ['p_r2ad','p_r3']:
    w,q=scores(R[k].values); ck=R.clicked.values
    print(k,'clicked rows: real',w[ck].mean().round(4),'q',q[ck].mean().round(4),'| unclicked q',q[~ck].mean().round(4),'| all q',q.mean().round(4))
    b=pd.cut(q[ck],[-.01,.01,.2,.4,.6,.8,.999,1.0]); print(pd.DataFrame({'b':b,'w':w[ck],'q':q[ck]}).groupby('b').agg(['mean','size']).round(3).to_string())
# off-slate
on=np.array([i in s for i,s in zip(R.p_r3,R.slate)]); print('p_r3 on slate',on.mean(), R.assign(on=on).groupby('seg').on.mean().round(3).to_dict())
print('r2ad on slate',np.mean([i in s for i,s in zip(R.p_r2ad,R.slate)]))
