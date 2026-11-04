import numpy as np, pandas as pd
from scipy.stats import rankdata, spearmanr
E=dict(np.load("dl/data/data/eval.npz")); NI=50000
j6=np.load("dl/box1_j6n16_ev.npy").ravel(); print("j6 ev",j6.shape,"mean",j6.mean().round(5),"std",j6.std().round(4))
# (1) within-event demeaned? under eval.npz row order, events = blocks? check r_ev structure
rev=E["r_ev"]; print("eval r_ev blocks of 10 consistent:",(rev.reshape(-1,10)==rev.reshape(-1,10)[:,:1]).all())
em=j6.reshape(-1,10).mean(1); print("per-event mean of j6_ev under eval.npz block order: mean |m| %.5f, max |m| %.4f (0 => aligned to eval.npz order)"%(np.abs(em).mean(),np.abs(em).max()))
# alternative orders: by rowid-sorted? by event id?
o=np.argsort(E["r_rowid"]); em2=j6[o].reshape(-1,10).mean(1); print("if j6 were in rowid-sorted order: mean |m| %.5f"%np.abs(em2).mean())
# (2) P10 vs P5 csv: both in submission order
p5=pd.read_csv("dl/box2_PROBE_P5.csv"); p10=pd.read_csv("dl/box2_PROBE_P10.csv"); assert (p5.rowid.values==p10.rowid.values).all()
print("csv rows",len(p5),"P5 unique values",p5.predicted_probability.nunique(),"P10 unique",p10.predicted_probability.nunique(), "decimals sample",p5.predicted_probability.values[:3])
# map eval.npz rows to csv order by rowid
pos=pd.Series(np.arange(len(E["r_rowid"])),index=E["r_rowid"]).reindex(p5.rowid.values).values; assert not np.isnan(pos).any(); pos=pos.astype(int)
j6c=j6[pos]; evc=rev[pos]
d=p10.predicted_probability.values-p5.predicted_probability.values
print("corr(P10-P5, j6 mapped by rowid):",np.corrcoef(d,j6c)[0,1].round(4), "| corr with j6 in csv row order (no mapping):",np.corrcoef(d,j6[:len(d)])[0,1].round(4))
# within-event: group csv rows by eval event id, spearman of d vs j6c within events (first 20000 events)
df=pd.DataFrame({"ev":evc,"d":d,"j":j6c}); g=df.groupby("ev")
rk=g.rank(); print("within-event corr(rank d, rank j6):",np.corrcoef(rk.d,rk.j)[0,1].round(4))
# also check P5 csv vs P5 ev score order: is P5 csv a rank transform? unique count ~ N?
print("P5 is rank-like (unique/N):",round(p5.predicted_probability.nunique()/len(p5),4))
