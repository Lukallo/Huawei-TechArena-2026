import pandas as pd,numpy as np, scipy.sparse as sp, hashlib,sys
pd.set_option('display.width',250)
f=pd.read_parquet('feat.parquet'); t0=f.timestamp.min()
f['day']=((f.timestamp-t0)//86400).astype(int)
um=pd.read_parquet('umap.parquet').set_index('u').user_id
half=um.map(lambda s:int(hashlib.md5(s.encode()).hexdigest(),16)%2).sort_index().to_numpy()
nu=f.u.max()+1; ni=f.i.max()+1
rng=np.random.default_rng(0)
def run(TD):
    tr=f[f.day<TD]; te=f[f.day==TD].copy()
    trf=tr[tr.pcn==0]; base=trf.groupby('uidx').clicked.mean()
    ia=trf.assign(exp=trf.uidx.map(base)).groupby('i').agg(c=('clicked','sum'),e=('exp','sum'))
    app=((ia.c+10)/(ia.e+10)).reindex(range(ni)).fillna(1).to_numpy()
    cnt=tr.groupby('i').clicked.sum().reindex(range(ni)).fillna(0).to_numpy()
    trc=tr[tr.clicked==1][['u','i']].drop_duplicates()
    def cooc(trc):
        M=sp.csr_matrix((np.ones(len(trc)),(trc.u.to_numpy(),trc.i.to_numpy())),shape=(nu,ni)); pop=np.asarray(M.sum(0)).ravel()
        Cn=(M.T@M).tocsr(); Cn.setdiag(0); S=(M@Cn).tocsr()
        s=np.asarray(S[te.u.to_numpy(),te.i.to_numpy()]).ravel(); ex=(np.asarray(M@pop).ravel())[te.u.to_numpy()]*pop[te.i.to_numpy()]/nu
        return s,ex
    s,ex=cooc(trc); te['s']=s; te['ex']=ex
    sh=trc.copy(); sh['i']=rng.permutation(sh.i.to_numpy())   # shuffled control: permute items among clicks (keeps user degree & item pop)
    s2,ex2=cooc(sh); te['s_sh']=s2; te['ex_sh']=ex2
    te['app']=app[te.i.to_numpy()]; te['cnt']=cnt[te.i.to_numpy()]
    pcs=np.where(te.pcn>0,1e6-te.pc_rank,0)
    te['S_base']=pcs+te.cnt
    te['S_app']=pcs+te.app
    for k in (0.5,1,2):
        te[f'S_cooc{k}']=pcs+te.app*((te.s+1)/(te.ex+1))**k
    te['S_cooc_sh']=pcs+te.app*((te.s_sh+1)/(te.ex_sh+1))
    te['S_rand']=rng.random(len(te))
    te['S_pos0']=-te.pos; te['S_pos2']=te.pos
    te['S_cooconly']=pcs+(te.s+1)/(te.ex+1)
    cl=te[te.e.isin(te.e[te.clicked==1])]
    cl=cl[cl.groupby('e').pos.transform('size')==3]
    cols=[c for c in te.columns if c.startswith('S_')]
    res={}
    for c in cols:
        mx=cl.groupby('e')[c].transform('max'); top=(cl[c]==mx); ntop=top.groupby(cl.e).transform('sum')
        res[c]=(cl.clicked*top/ntop).groupby(cl.e).sum()
    R=pd.DataFrame(res); R['u']=cl.groupby('e').u.first()
    R['fresh']=(cl.assign(p=cl.pcn>0).groupby('e').p.sum()==0)
    for name,RR in [('ALL clicked slates',R),('all-fresh slates',R[R.fresh])]:
        U=RR.groupby('u')[cols].sum(); N=RR.groupby('u').size(); us=U.index.to_numpy()
        idx=rng.integers(0,len(U),(300,len(U))); 
        print(f'--- test day {TD} {name}: n slates {len(RR)}')
        b0=U['S_base'].to_numpy(); n=N.to_numpy()
        for c in cols:
            x=U[c].to_numpy(); v=x.sum()/n.sum(); d=(x-b0)
            bd=(d[idx].sum(1)/n[idx].sum(1)); h=[d[half[us]==k].sum()/n[half[us]==k].sum() for k in (0,1)]
            print(f'{c:12s} acc {v:.4f}  diff vs base {d.sum()/n.sum():+.4f} (SE {bd.std():.4f}, z {d.sum()/n.sum()/max(bd.std(),1e-9):+.1f}) halves {h[0]:+.4f}/{h[1]:+.4f}')
    return te
te=run(2); run(1)
te=te[te.pcn==0]; te['lift']=(te.s+1)/(te.ex+1)
print('fresh day2 CTR by raw cooc s'); print(te.groupby(pd.cut(te.s,[0,1,2,3,4,6,9,100],right=False),observed=True).agg(ctr=('clicked','mean'),n=('clicked','size'),app=('app','mean'),ucl=('ucl','mean')))
print('by lift tail'); print(te.groupby(pd.cut(te.lift,[0,.9,1.1,1.5,2,3,5,100]),observed=True).agg(ctr=('clicked','mean'),n=('clicked','size'),app=('app','mean'),ucl=('ucl','mean')))
