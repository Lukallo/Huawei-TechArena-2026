import numpy as np
from sklearn.metrics import roc_auc_score
exec(open("work/slope.py").read().split("fold=lambda")[0].split("def within_demean")[0])  # reuse loaders + item_vectors/taste_col
hc=r_click.reshape(-1,10).sum(1); hl=np.diff(h_off)
# repeat items in slate
ev_idx=np.repeat(np.arange(len(e_ts)),np.diff(h_off))
# for each row: is item in the event's history? build set via sorting
key_h=np.unique(ev_idx.astype(np.int64)*NI+h_item.astype(np.int64))
key_r=r_ev.astype(np.int64)*NI+r_item.astype(np.int64)
rep=np.isin(key_r,key_h); print("rows that are repeats:",rep.mean(), "click rate repeat",r_click[rep].mean(),"non-repeat",r_click[~rep].mean())
nrep=rep.reshape(-1,10).sum(1)
for k in range(0,4): m=nrep==k; print(f"slates with {k} repeat items: {m.mean():.4f}, has-click {hc[m].mean():.4f} (n={m.sum()})")
m=nrep>=4; print("4+:",m.mean(),hc[m].mean())
# has-click vs crude taste match of the slate at C4 on events in day 4-6 (features from <C4 clicks)
C4=C0+4*86400; V,_=item_vectors(C4)
evs=np.where(e_ts>=C4)[0]; rows=np.concatenate([np.arange(e*10,e*10+10) for e in evs[:60000]])
tc=taste_col(rows,V).reshape(-1,10); y=r_click[rows].reshape(-1,10); h=y.sum(1)
hlen=hl[evs[:60000]]; ok=hlen>=5
S=np.exp(6*tc).sum(1); mx=tc.max(1); mean=tc.mean(1)
print("events",ok.sum(),"has-click AUC from slate S (beta 6):",roc_auc_score(h[ok],S[ok]),"from max cos:",roc_auc_score(h[ok],mx[ok]),"from mean cos:",roc_auc_score(h[ok],mean[ok]))
# within-event AUC of taste for these events
from scipy.stats import rankdata
cl=h==1; r=rankdata(tc[cl],axis=1); print("within AUC crude taste:",(((r*y[cl]).sum(1)-1)/9).mean())
# has-click by quintile of S
q=np.quantile(S[ok],[0.2,0.4,0.6,0.8]); b=np.digitize(S[ok],q)
print("has-click by S quintile:",[round(h[ok][b==i].mean(),4) for i in range(5)])
# first-ever events (no prior train events) with empty history
first=np.ones(len(e_ts),bool); order=np.lexsort((e_ts,e_user)); eu=e_user[order]; first[order[1:]]=eu[1:]!=eu[:-1]
m=first&(hl==0); print("first train event & empty history: n",m.sum(),"has-click",hc[m].mean())
m=(~first)&(hl==0); print("later event & empty history: n",m.sum(),"has-click",hc[m].mean())
