import numpy as np, sys
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import rankdata, norm
src=open("work/slope.py").read(); exec(src.split("def within_demean")[0]); exec("fold="+src.split("fold=")[1].split("\n")[0])
K=8
hc_all=r_click.reshape(-1,10).sum(1); hl=np.diff(h_off)
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]
p5=np.load("dl/box2_PROBE_P5_va.npy"); s=p5.reshape(-1,10); m5=s.mean(1); h=y.reshape(-1,10).sum(1)
C4=C0+4*86400; V,_=item_vectors(C4); tc=taste_col(rows,V).reshape(-1,10)
hlen=hl[evs]
# repeats
ev_idx=np.repeat(np.arange(len(e_ts)),np.diff(h_off)); key_h=np.unique(ev_idx.astype(np.int64)*NI+h_item.astype(np.int64))
rep=np.isin(ev.astype(np.int64)*NI+r_item[rows].astype(np.int64),key_h).reshape(-1,10)
# item popularity < C4 (clicks, impressions)
pre=rts<C4; icl=np.bincount(r_item[pre],r_click[pre],minlength=NI); iim=np.bincount(r_item[pre],minlength=NI)
pop=np.log1p(icl[r_item[rows]]).reshape(-1,10); ctr=((icl+1)/(iim+20))[r_item[rows]].reshape(-1,10)
feats=np.c_[m5, s.max(1), s.std(1), np.log(np.exp(4*tc).sum(1)), np.log(np.exp(6*tc).sum(1)), np.log(np.exp(8*tc).sum(1)), tc.max(1), tc.mean(1), np.sort(tc,1)[:,-2], rep.sum(1), (rep*tc).max(1), hlen, pop.mean(1), pop.max(1), ctr.sum(1), np.log(ctr*np.exp(6*tc)).max(1)]
names="m5 max5 std5 lS4 lS6 lS8 maxc meanc c2 nrep repc hlen popm popx ctrs mix".split()
f=fold(evs)
for nm,col in zip(names,feats.T): print(f"has-click AUC {nm}: {roc_auc_score(h,col):.4f}")
ok=hlen>=5; print("h_len>=5 events:",ok.mean(),"m5:",roc_auc_score(h[ok],m5[ok]),"lS6:",roc_auc_score(h[ok],feats[ok,4]))
# honest: fit has-click GBDT on select halves, score confirm halves, both directions
def run(sel,conf,cols,label):
    ms=np.isin(f,sel); mc=np.isin(f,conf)
    clf=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=200,l2_regularization=1.0)
    clf.fit(feats[ms][:,cols],h[ms]); pa=clf.predict_proba(feats[:,cols])[:,1]
    print(f"{label} sel{sel}: has-click AUC on confirm: model {roc_auc_score(h[mc],pa[mc]):.4f} vs m5 {roc_auc_score(h[mc],m5[mc]):.4f}")
    # ADD gate: offset = z(logit pa) at event level, g chosen on select, read on confirm
    off=np.repeat(norm.ppf(np.clip(pa,1e-4,1-1e-4)),10); off=(off-off.mean())/off.std()
    rs=np.repeat(ms,10); rc=np.repeat(mc,10)
    gs=np.linspace(0,0.5,51); a=[roc_auc_score(y[rs],p5[rs]+g*off[rs]) for g in gs]; g=gs[int(np.argmax(a))]
    base=roc_auc_score(y[rc],p5[rc]); d=roc_auc_score(y[rc],p5[rc]+g*off[rc])-base
    # per-half confirm
    per=[roc_auc_score(y[np.repeat(f==c,10)],p5[np.repeat(f==c,10)]+g*off[np.repeat(f==c,10)])-roc_auc_score(y[np.repeat(f==c,10)],p5[np.repeat(f==c,10)]) for c in conf]
    print(f"   ADD on P5: g {g:.3f} (select gain {(max(a)-a[0])*1e5:.1f}e-5), confirm gain {d*1e5:.1f}e-5, per half {[round(x*1e5,1) for x in per]}")
    return pa
allc=list(range(len(names)))
for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
    run(sel,conf,allc,"all feats")
    run(sel,conf,[0,1,2],"P5-only feats")
    run(sel,conf,[i for i in allc if i not in (0,1,2)],"no-P5 feats")
