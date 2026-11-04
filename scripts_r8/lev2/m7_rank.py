# M3: LightGBM on the target-encoding / ID-cross view (tefeat.py), frames = users' first events after 3 earlier cuts.
import sys, time, numpy as np, lightgbm as lgb
sys.path.insert(0, __file__.rsplit("/",1)[0].rsplit("\\",1)[0]); from tefeat import grp_fit, first_rows; from tefeat3 import feats; from common import CUTS, R
leg=sys.argv[1]; NR=int(sys.argv[2]) if len(sys.argv)>2 else 300; tag=sys.argv[3] if len(sys.argv)>3 else "m7"
t0=time.time(); T=dict(np.load(R+"data/train.npz")); D=86400; C=CUTS[leg]; cuts=[C-3*D,C-2*D,C-D]
g=grp_fit(T,cuts[0]); print("grp",time.time()-t0,flush=True)
Xs=[];ys=[];GR=[]
for ck in cuts:
    rows=first_rows(T,ck,min(ck+3*D,C)); rows=rows[np.argsort(T["r_ev"][rows],kind="stable")]; GR.append(np.unique(T["r_ev"][rows],return_counts=True)[1]); X,names=feats(T,T,rows,ck,g); Xs.append(X); ys.append(T["r_click"][rows]); print("frame",ck,len(rows),time.time()-t0,flush=True)
X=np.vstack(Xs); y=np.concatenate(ys)
if leg=="ev":
    E=dict(np.load(R+"data/eval.npz")); P=np.load(R+"data/r8/pool_r6_rg.npz"); ix={r:i for i,r in enumerate(E["r_rowid"].astype(str))}
    rows=np.array([ix[r] for r in P["ev_rowid"].astype(str)]); src=E
else:
    rows=(np.load(R+"data/r8/pool_r6_rg.npz")["va_rowidx"] if leg=="va" else np.load(R+"data/r8/d6/box5_d6_rows.npy")).astype(np.int64); src=T
Xt,_=feats(T,src,rows,C,g); print("target",len(rows),time.time()-t0,flush=True)
prm=dict(objective="lambdarank",lambdarank_truncation_level=10,eval_at=[10],learning_rate=0.05,num_leaves=63,min_data_in_leaf=200,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,verbose=-1,num_threads=6,seed=0)
bst=lgb.train(prm,lgb.Dataset(X,y,group=np.concatenate(GR),feature_name=names),NR)
s=bst.predict(Xt,raw_score=True).astype(np.float32); np.save(__file__.replace("m7_rank.py",f"{tag}_{leg}.npy"),s)
if leg!="ev":
    from sklearn.metrics import roc_auc_score; yt=T["r_click"][rows]; print("AUC",roc_auc_score(yt,s),flush=True)
imp=bst.feature_importance("gain"); o=np.argsort(-imp); print([ (names[k],int(imp[k]/imp.sum()*1000)) for k in o[:15]])
print("done",time.time()-t0)
