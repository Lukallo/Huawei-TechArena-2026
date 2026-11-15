import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
H="C:/Users/luka/Documents/Huawei/"
def prep(df):
    df['itemID']=df.itemID.astype(object); df['user_id']=df.user_id.astype(object)
    t=pd.to_datetime(df.timestamp,unit='s'); df['b']=t.dt.hour//4; df['day']=df.timestamp//86400-df.timestamp.min()//86400
    df['s']=df.day*6+df.b; return df
def disp2(df,minn):
    gl=df.groupby('s').clicked.mean(); df=df.assign(r=df.s.map(gl).astype(float))
    g=df.groupby(['itemID','s']).agg(k=('clicked','sum'),n=('clicked','size'),r=('r','first')).reset_index()
    tot=g.groupby('itemID').agg(K=('k','sum'),N=('n','sum'),R=('r',lambda x:0)); 
    # item lift: K / sum(n*r)
    g['er']=g.n*g.r; lift=g.groupby('itemID').k.sum()/g.groupby('itemID').er.sum()
    N=g.groupby('itemID').n.sum(); keep=N[N>=minn].index; g=g[g.itemID.isin(keep)]
    e=g.er*g.itemID.map(lift.to_dict()).astype(float); p=e/g.n; v=e*(1-p)
    chi=((g.k-e)**2/v).sum(); df_=len(g)-len(keep)
    return len(keep), round(chi/df_,3), df_
for name,p in [('R3',H+"phase-2-round-3-input/feedback_long.parquet"),('R1log',H+"phase-2-round-1-input/feedback_long.csv"),('R1labels',H+"phase-2-round-1-labels.csv")]:
    df=prep(pd.read_parquet(p) if p.endswith('parquet') else pd.read_csv(p))
    print(name,'slot(day*6+bucket) CTR%',(df.groupby('s').clicked.mean()*100).round(2).tolist())
    for m in ([300,1000] if name=='R3' else [40,100] if name=='R1log' else [100,200]):
        print(' ',name,'item x slot dispersion (after global slot control), minn',m,disp2(df,m))
    ev=df.groupby('event_id').agg(k=('clicked','max'),s=('s','first')); print(' event click rate by slot %',(ev.groupby('s').k.mean()*100).round(1).tolist()[:18])
