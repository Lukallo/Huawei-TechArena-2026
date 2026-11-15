import sys, hashlib, numpy as np, pandas as pd
from scipy.optimize import minimize
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/cons'
T0=1736380800; DAY=86400
G=pd.read_parquet('C:/Users/luka/Documents/Huawei/wt_data2/venue_data/round-3/phase-2-round-3-labels.GAME.parquet')
G['user_id']=G.user_id.astype(str); G['itemID']=G.itemID.astype(str)
O=pd.read_parquet('C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/cmev/ours.parquet')
O['ours']=1; G=G.merge(O[['user_id','timestamp','itemID','ours']],on=['user_id','timestamp','itemID'],how='left'); G['ours']=G.ours.fillna(0).astype(bool)
W1=sys.argv[2]=='W1'
F=pd.read_parquet(S+'/c3/feedback_long.parquet')
F=F[F.timestamp<T0]  # logging only from file; game from G
F=pd.concat([F.assign(ours=False),G[list(F.columns)+['ours']]],ignore_index=True)
F['user_id']=F.user_id.astype(str); F['itemID']=F.itemID.astype(str); F['event_id']=F.event_id.astype(str)
G['user_id']=G.user_id.astype(str); G['itemID']=G.itemID.astype(str)
FN=['clog','cgame','msl','mnever','hsl','ever','f','pop','shown']
def feats(H):
    h=F[F.timestamp<H]
    g=h.groupby(['user_id','itemID'])
    a=pd.DataFrame({'shows':g.size(),'clicks':g.clicked.sum()})
    a['clog']=h[h.timestamp<T0].groupby(['user_id','itemID']).clicked.sum().reindex(a.index).fillna(0)
    a['cgame']=a.clicks-a.clog
    lc=h[h.clicked==1].groupby(['user_id','itemID']).timestamp.max()
    a['lct']=lc.reindex(a.index)
    hh=h.join(a.lct,on=['user_id','itemID'])
    ms=hh[(hh.clicked==0)&(hh.timestamp>hh.lct)].groupby(['user_id','itemID']).size()
    a['msl']=ms.reindex(a.index).fillna(0)
    gm=h[h.timestamp>=T0]
    ne=gm.groupby('user_id').event_id.nunique()
    gmo=gm[~gm.ours] if W1 else gm
    off=gmo.drop_duplicates(['user_id','event_id','itemID']).groupby(['user_id','itemID']).size()
    a['f']=(off.reindex(a.index).fillna(0)/ne.reindex(a.index.get_level_values(0)).fillna(1).values.clip(1))
    pop=h[(h.timestamp>=H-3*DAY)&(h.clicked==1)].groupby('itemID').size()
    ever=(a.clicks>0).astype(float)
    X=pd.DataFrame(index=a.index)
    X['clog']=np.log1p(a.clog); X['cgame']=np.log1p(a.cgame)
    X['msl']=np.log1p(a.msl)*ever; X['mnever']=np.log1p(a.shows)*(1-ever)
    X['hsl']=np.log1p(((H-a.lct)/3600).fillna(0))*ever; X['ever']=ever; X['f']=a.f; X['shown']=1.0
    return X, pop
def design(R, X, pop):
    # R: DataFrame sid,user_id,itemID
    d=R.join(X,on=['user_id','itemID'])
    for c in FN:
        if c!='pop': d[c]=d[c].fillna(0)
    d['pop']=np.log1p(pop.reindex(d.itemID).fillna(0).values)
    return d
def nll(b,M,sid,y,ns):
    z=M@b; m=np.zeros(ns); np.maximum.at(m,sid,z) if False else None
    e=np.exp(z-z.max()); den=np.bincount(sid,e,ns); p=e/den[sid]
    ll=(y*z).sum()-(np.log(den)+z.max()).sum()
    gr=M.T@(y-p)
    return -ll+0.5*1e-3*(b@b), -gr+1e-3*b
def fit(d):
    sid=d.sid.values; ns=sid.max()+1; M=d[FN].values.astype(float); y=d.y.values.astype(float)
    r=minimize(nll,np.zeros(len(FN)),args=(M,sid,y,ns),jac=True,method='L-BFGS-B')
    return r.x
def probs(d,b):
    z=d[FN].values@b; sid=d.sid.values; ns=sid.max()+1
    mx=np.full(ns,-1e9); np.maximum.at(mx,sid,z); e=np.exp(z-mx[sid]); den=np.bincount(sid,e,ns)
    return e/den[sid]
D=S+'/../consgrid'
c=sys.argv[1]; WN=sys.argv[2]
cut={'c2':T0+2*DAY,'c3':T0+3*DAY}[c]
Xtr,poptr=feats(cut-DAY)
tr=G[(G.timestamp>=cut-DAY)&(G.timestamp<cut)].copy()
ck=tr.groupby(['user_id','timestamp']).clicked.transform('max'); tr=tr[ck==1].drop_duplicates(['user_id','timestamp','itemID'])
tr['sid']=tr.groupby(['user_id','timestamp']).ngroup(); tr['y']=tr.clicked
b=fit(design(tr[['sid','user_id','itemID','y']],Xtr,poptr))
X,pop=feats(cut)
x=pd.read_parquet(f'{S}/{c}/x_pred.parquet')[['rowid','user_id','timestamp']].astype({'rowid':str,'user_id':str})
te=G[G.timestamp>=cut].drop_duplicates(['user_id','timestamp','itemID'])
te=te[te.groupby(['user_id','timestamp']).clicked.transform('max')==1]
te_full=te
if W1: te=te[~te.ours]
rows=te_full.groupby(['user_id','timestamp']).agg(n=('itemID','size')).reset_index().merge(x,on=['user_id','timestamp']).reset_index(drop=True)
rows['sid']=np.arange(len(rows))
te=te.merge(rows[['user_id','timestamp','sid']],on=['user_id','timestamp'])
dte=design(te[['sid','user_id','itemID']].assign(y=te.clicked.values),X,pop)
names=['A20','BASE']
P={n:pd.read_csv((f'C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/gms/g1_{c}.csv' if n=='BASE' else f'{D}/p/{WN}_{c}/{n}.csv'),dtype=str).set_index('rowid').itemID.reindex(rows.rowid).values for n in names}
slate_items=te.groupby('sid').itemID.apply(set).reindex(rows.sid).values
slate_items=np.array([s if isinstance(s,set) else set() for s in slate_items],dtype=object)
ugg=G[(G.timestamp>=T0)&(G.timestamp<cut)]
if W1: ugg=ugg[~ugg.ours]
ug=ugg.drop_duplicates(['user_id','itemID'])[['user_id','itemID']]
uf,uidx=np.unique(rows.user_id.values,return_inverse=True); nu=len(uf)
umap=pd.Series(np.arange(nu),index=uf)
ug=ug[ug.user_id.isin(umap.index)].copy(); ug['sid']=umap.reindex(ug.user_id).values
r2set=ug.groupby('sid').itemID.apply(set).reindex(np.arange(nu)).values
r2set=np.array([s if isinstance(s,set) else set() for s in r2set],dtype=object)
def credit_gen(pk, base, sids, users, sets):
    pk=np.where(pd.isna(pk),'__none__',pk)
    add=np.array([p not in s for p,s in zip(pk,sets)])
    ext=pd.DataFrame({'sid':sids[add],'user_id':users[add],'itemID':pk[add],'y':0})
    dd=pd.concat([base,ext],ignore_index=True).drop_duplicates(['sid','itemID'])
    dd=design(dd,X,pop); pr=probs(dd,b)
    key=pd.Series(pr,index=pd.MultiIndex.from_arrays([dd.sid.values,dd.itemID.values]))
    return key.reindex(pd.MultiIndex.from_arrays([sids,pk])).values
base1=dte[['sid','user_id','itemID','y']]; base2=ug[['sid','user_id','itemID']].assign(y=0)
def credit(pk):
    return credit_gen(pk,base1,rows.sid.values,rows.user_id.values,slate_items), credit_gen(pk,base2,uidx,rows.user_id.values,r2set[uidx])
half=np.array([int(hashlib.md5(u.encode()).hexdigest(),16)%2 for u in uf])[uidx]
W=np.random.default_rng(0).poisson(1,(200,nu))
def st(df):
    su=np.bincount(uidx,df,nu); cu=np.bincount(uidx,minlength=nu).astype(float); bs=(W@su)/(W@cu); se=bs.std(); g=df.mean()
    return g, g/se if se>0 else 0.0, df[half==0].mean(), df[half==1].mean()
cr,_=credit(P['A20']); cb,_=credit(P['BASE'])
dff=np.nan_to_num(cb-cr)  # CONSC minus MDW5C
day=((rows.timestamp.values-T0)//DAY).astype(int)
print(f'== {c} {WN} rows {len(rows)} changed {(P["A20"]!=P["BASE"]).mean():.3f}  overall G1-CONSC {dff.mean()*100:+.2f} pt',flush=True)
for dd in sorted(set(day)):
    m=day==dd; su=np.bincount(uidx[m],dff[m],nu); cu=np.bincount(uidx[m],minlength=nu).astype(float); bs=(W@su)/np.maximum(W@cu,1e-9); 
    print(f'  game day {dd}: rows {m.sum()} gain {dff[m].mean()*100:+.2f} pt (SE {bs.std()*100:.2f}) halves {dff[m&(half==0)].mean()*100:+.2f}/{dff[m&(half==1)].mean()*100:+.2f}',flush=True)
