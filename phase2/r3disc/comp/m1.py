import pandas as pd, numpy as np, lightgbm as lgb, hashlib, sys
from feat2 import FEATS
pd.set_option('display.width',250)
def half(u): return int(hashlib.md5(u.encode()).hexdigest(),16)%2
def fit(X, feats=FEATS, rounds=300):
    X=X.sort_values('row'); grp=X.groupby('row',sort=False).size().values
    ds=lgb.Dataset(X[feats],X.win,group=grp)
    return lgb.train(dict(objective='lambdarank',lambdarank_truncation_level=1,ndcg_eval_at=[1],learning_rate=0.05,num_leaves=31,min_data_in_leaf=100,verbose=-1,label_gain=[0,1],seed=1),ds,rounds)
def boot(df,cols,B=200,seed=0):
    # df: one line per clicked row with uid and 0/1 cols ; user bootstrap SE of means and diffs vs first col
    g=df.groupby('uid')[cols].sum(); n=df.groupby('uid').size(); rng=np.random.default_rng(seed)
    res=[]
    for b in range(B):
        i=rng.integers(0,len(g),len(g)); res.append(g.values[i].sum(0)/n.values[i].sum())
    res=np.array(res); return res.std(0), (res-res[:,[0]]).std(0)
def evaluate(C,m,name,feats=FEATS):
    C=C[C.clk].copy(); C['sc']=m.predict(C[feats])
    C['p1']=(C.crank==1)
    rows=C.groupby('row').agg(uid=('uid','first'),warm=('p1','max')).reset_index()
    def pick(df,col,nm):
        i=df.groupby('row')[col].idxmax(); p=df.loc[i,['row','win','on','item']].rename(columns={'win':nm+'_w','on':nm+'_on','item':nm+'_it'}); return p
    R=rows.merge(pick(C[C.on==1],'sc','slate'),on='row')          # argmax among slate items (needs slate knowledge)
    R=R.merge(pick(C,'sc','all'),on='row')                         # argmax among all candidates (implementable)
    Cp=C[(C.c>0)]; R=R.merge(pick(Cp,'sc','past'),on='row',how='left')   # argmax among valid past clicks
    R=R.merge(C[C.ours==1][['row','win','item']].rename(columns={'win':'ours_w','item':'ours_it'}),on='row',how='left')
    R=R.merge(C[C.p1][['row','win','on','item']].rename(columns={'win':'m2_w','on':'m2_on','item':'m2_it'}),on='row',how='left')
    # mode2 fallback = ours on non-warm rows
    R['m2_w']=R.m2_w.fillna(R.ours_w); R['m2_on']=R.m2_on.fillna(1)
    for k in ['past']: 
        R[k+'_w']=R[k+'_w'].fillna(R.ours_w); R[k+'_on']=R[k+'_on'].fillna(1)
    R['allLB']=R.all_w*R.all_on; R['pastLB']=R.past_w*R.past_on
    cols=['m2_w','ours_w','slate_w','allLB','pastLB']
    se,sed=boot(R,cols)
    print(f'--- {name}: clicked rows {len(R)}')
    for c,s,sd in zip(cols,se,sed): print(f'  {c:9s} {100*R[c].mean():6.2f} ±{100*s:.2f}   vs m2 {100*(R[c].mean()-R.m2_w.mean()):+.2f} ±{100*sd:.2f}')
    for k in ['all','past']:
        on=R[k+'_on']==1; dif=R[k+'_it']!=R.m2_it
        print(f'  {k}: on-slate share {on.mean():.3f}; on-slate score {100*R[on][k+"_w"].mean():.2f} (m2 same rows {100*R[on].m2_w.mean():.2f}); differs from m2 {dif.mean():.3f}; of differing: on-slate {on[dif].mean():.3f}, on-slate&differ: pick {100*R[on&dif][k+"_w"].mean():.2f} vs m2 {100*R[on&dif].m2_w.mean():.2f} n={int((on&dif).sum())}')
    return R
if __name__=='__main__':
    C=pd.read_parquet('cand2.parquet'); C['h']=C.uid.map(half)
    tr=C[(C.h==0)&C.clk&(C.on==1)]; m=fit(tr)
    imp=pd.Series(m.feature_importance('gain'),FEATS).sort_values(ascending=False); print((imp/imp.sum()).round(3).head(15).to_dict())
    evaluate(C[C.h==1],m,'r2 train half0 -> test half1')
    m.save_model('m_r2h0.txt')
