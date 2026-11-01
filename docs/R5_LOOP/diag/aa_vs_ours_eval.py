import sys, numpy as np, polars as pl
from scipy.stats import rankdata
e=np.load('data/eval.npz'); rid=e['r_rowid']; rev=e['r_ev']
R=np.load('data/final_Rev.npy'); X=np.load('data/final_Xev.npy',mmap_mode='r'); cols=open('data/final_cols.txt').read().split()
def load(f,name):
    d=pl.read_csv(f); m=dict(zip(d['rowid'].to_list(),d['predicted_probability'].to_numpy()))
    return np.array([m[r] for r in rid])
aa=load(sys.argv[1],'aa'); us=load(sys.argv[2],'us')
# X rows ordered by R (row index into eval rows)
aaX=aa[R]; usX=us[R]
ra=rankdata(aaX)/len(aaX); ru=rankdata(usX)/len(usX); d=ra-ru
g=lambda c: np.asarray(X[:,cols.index(c)])
seg={'repeat':g('in_hist_cnt')>0,'nonrep':g('in_hist_cnt')==0,'cold u_imp=0':g('u_imp')==0,'h_len<5':g('h_len')<5,'h_len=20':g('h_len')>=20,
     'hrs>72':g('hrs_since_cut')>72,'hrs<12':g('hrs_since_cut')<12}
print('overall |d| mean',np.abs(d).mean())
for k,m in seg.items():
    print(f'{k:14s} share {m.mean():.3f} mean(rankAA-rankUs) {d[m].mean():+.4f}  mean|d| {np.abs(d[m]).mean():.4f}  spearman-ish corr {np.corrcoef(ra[m],ru[m])[0,1]:.4f}')
# event-level: sum of p
ev=rev[R]; n=ev.max()+1
Sa=np.bincount(ev,weights=aaX,minlength=n); Su=np.bincount(ev,weights=usX,minlength=n)
print('event sum corr (logit)',np.corrcoef(np.log(Sa/(1-np.minimum(Sa,.999))),np.log(Su/(1-np.minimum(Su,.999))))[0,1], 'mean sums',Sa.mean(),Su.mean())
# within-event share agreement
sa=aaX/Sa[ev]; su=usX/Su[ev]
print('within-event share corr',np.corrcoef(np.log(sa),np.log(su))[0,1])
