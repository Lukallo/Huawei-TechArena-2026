# Round-1 vs round-2 replay of simple re-offer rules with my own implementation: decay of a round-selected rule, field drift.
import numpy as np, pandas as pd, json, pickle, itertools, hashlib
D='C:/ta/data/'
GRID=[(m,d) for m in (0,0.05,0.1,0.2,0.3) for d in (0,0.05,0.1,0.2)]
def load(rnd):
    I=D+f'r{rnd}in/'
    fb=pd.read_parquet(I+'feedback_long.parquet'); x=pd.read_parquet(I+'x_pred.parquet'); cat=pd.read_parquet(I+'catalog.parquet')
    w=json.load(open(I+'round_config.json'))['window']
    lab=pd.read_csv(D+('r1lab/phase-2-round-1-labels.csv.gz' if rnd==1 else 'r2lab/phase-2-round-2-labels.csv.gz'))
    lab=lab[(lab.timestamp>=w[0])&(lab.timestamp<w[1])]
    ours=pd.read_csv(D+('r1lab/r1_ours_submitted_model_r1sf.csv' if rnd==1 else 'r2ours/r2_ours_submitted_model_r2ad.csv'))
    return fb,x,cat,lab,ours
def events(df):
    g=df.groupby('event_id',sort=False)
    e=g.agg(user=('user_id','first'),t=('timestamp','first'),items=('itemID',tuple))
    c=df[df.clicked==1].drop_duplicates('event_id').set_index('event_id').itemID
    e['click']=c.reindex(e.index); return e
def run(rnd):
    fb,x,cat,lab,ours=load(rnd)
    vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
    E=events(fb); L=events(lab)
    L=L.reset_index().drop_duplicates(['user','t']).set_index(['user','t'])
    x=x.merge(ours.rename(columns={'itemID':'ours'}),on='rowid')
    key=list(zip(x.user_id,x.timestamp)); 
    sl=L['items'].reindex(key).values; ck=L['click'].reindex(key).values
    x['slate']=sl; x['click']=[c if isinstance(c,str) else None for c in ck]
    x['has']=[isinstance(s,tuple) for s in sl]
    print('round',rnd,'rows',len(x),'matched',x.has.mean(),'click rate',np.mean([c is not None for c in x.click]))
    evu={}
    for u,t,it,c in zip(E.user,E.t,E['items'],E.click): evu.setdefault(u,[]).append((t,it,c if isinstance(c,str) else None))
    rows={}
    for i,(u,t) in enumerate(zip(x.user_id,x.timestamp)): rows.setdefault(u,[]).append((t,i))
    n=len(x); P={g:[None]*n for g in GRID}; P['recent']=[None]*n; P['count']=[None]*n
    seg=['']*n; nval=np.zeros(n,int)
    # prev-window most-clicked item by distinct users (for new users)
    for u,RR in rows.items():
        Ev=sorted(evu.get(u,[]),key=lambda e:e[0]); RR.sort(); cnt={};shw={};lastc={};since={};j=0
        for t,r in RR:
            while j<len(Ev) and Ev[j][0]<t:
                _,ds,cc=Ev[j]
                for ci in set(ds):
                    shw[ci]=shw.get(ci,0)+1
                    if ci in lastc and ci!=cc: since[ci]=since.get(ci,0)+1
                if cc is not None: cnt[cc]=cnt.get(cc,0)+1; lastc[cc]=j; since[cc]=0
                j+=1
            val=[ci for ci in cnt if ci in vf and vf[ci]<=t<vt[ci]]
            nval[r]=len(val)
            if not Ev: seg[r]='new'; continue
            if not val: seg[r]='nohist'; continue
            cs=sorted((cnt[c] for c in val),reverse=True)
            seg[r]='1click' if cs[0]==1 else ('tie' if len(cs)>1 and cs[1]==cs[0] else 'fav')
            P['recent'][r]=max(val,key=lambda c:lastc[c]); P['count'][r]=max(val,key=lambda c:(cnt[c],lastc[c]))
            for (m,d) in GRID:
                def sc(ci):
                    c=cnt[ci]; num=c-m*(shw.get(ci,c)-c)
                    return ((num/(1+d*since.get(ci,0))) if num>0 else num, lastc[ci])
                P[(m,d)][r]=max(val,key=sc)
    x['seg']=seg; x['nval']=nval
    for k,v in P.items(): x['p_'+str(k)]=v
    x['n_slate']=[len(set(s)) if isinstance(s,tuple) else 0 for s in x.slate]
    x.to_pickle(f'rep_r{rnd}.pkl'); return x
for r in (1,2): run(r)
