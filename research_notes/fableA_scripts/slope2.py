import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score
from scipy.stats import norm
cols=json.load(open("dl/box3_r170_X_columns.json")); held=set(cols["held_at_c4"]); names=cols["columns"]; common=[k for k,n in enumerate(names) if n not in held]
def gate(base,off,y,ev,label,gs=np.r_[np.linspace(-0.1,0.3,81)]):
    f=fold(ev); off=(off-off.mean())/off.std(); out=[]
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f,sel); a=[roc_auc_score(y[ms],base[ms]+g*off[ms]) for g in gs]; g=gs[int(np.argmax(a))]
        per=[roc_auc_score(y[f==c],base[f==c]+g*off[f==c])-roc_auc_score(y[f==c],base[f==c]) for c in conf]; out.append((g,per))
    print(f"{label:48s} g {out[0][0]:+.3f}/{out[1][0]:+.3f} confirm e-5 {np.round(np.array(out[0][1])*1e5,1)} {np.round(np.array(out[1][1])*1e5,1)}",flush=True)
for cut_day,Xf,rowsf,yf in [(3,"dl/box3_r170_X_c3.npy","dl/box3_c3_rows.npy","dl/box3_c3_y.npy"),(4,"dl/box3_r170_X_c4.npy",None,None)]:
    cut=C0+cut_day*86400; X=np.load(Xf)
    if rowsf: rows=np.load(rowsf); y=np.load(yf).astype(int)
    else: Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int)
    ev=r_ev[rows]; V=item_vectors(cut); evs=ev.reshape(-1,10)[:,0]; U=user_vectors(evs,V)
    tc=np.einsum('ek,eik->ei',U,V[r_item[rows]].reshape(-1,10,V.shape[1])).ravel()
    base=np.zeros(len(rows))
    for k in common: base+=norm.ppf(rankdata(X[:,k])/(len(rows)+1))
    base/=len(common); Y10=y.reshape(-1,10)
    print(f"C{cut_day}: rows {len(rows)} base AUC {roc_auc_score(y,base):.5f} within {wauc(base.reshape(-1,10),Y10):.4f}; crude taste within {wauc(tc.reshape(-1,10),Y10):.4f}")
    gate(base,within_demean(tc,ev),y,ev,f"C{cut_day} centred taste cos (within) on rank-mean(18)")
    # taste x popularity within (the s2pt-type piece): cos * log1p(item clicks<cut)
    pre=rts<cut; icl=np.bincount(r_item[pre],r_click[pre],minlength=NI); pop=np.log1p(icl[r_item[rows]])
    gate(base,within_demean(tc*pop,ev),y,ev,f"C{cut_day} taste x log-pop (within)")
    gate(base,within_demean(np.maximum(tc,0)**2,ev),y,ev,f"C{cut_day} relu(cos)^2 (within, sharpening)")
    if cut_day==4:
        p5=np.load("dl/box2_PROBE_P5_va.npy"); gate(p5,within_demean(tc,ev),y,ev,"C4 centred taste cos on P5"); gate(p5,within_demean(tc*pop,ev),y,ev,"C4 taste x log-pop on P5")
