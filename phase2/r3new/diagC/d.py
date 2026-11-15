import pandas as pd, numpy as np
H="C:/Users/luka/Documents/Huawei/"
def prep(df):
    df=df.copy(); t=pd.to_datetime(df.timestamp,unit='s')
    df['h']=t.dt.hour; df['wd']=t.dt.weekday; df['b']=df.h//4; df['day']=(df.timestamp//86400)
    return df
def disp(df,minn=300):
    g=df.groupby(['itemID','b']).clicked.agg(['sum','count']).reset_index()
    tot=g.groupby('itemID')[['sum','count']].sum(); tot=tot[tot['count']>=minn]
    g=g[g.itemID.isin(tot.index)]
    p=g.itemID.map((tot['sum']/tot['count']).to_dict()).astype(float)
    e=g['count'].astype(float)*p; v=e*(1-p)
    ok=(v>0)
    chi=(((g['sum']-e)**2)/v.where(ok)).groupby(g.itemID).sum()
    nb=g.groupby('itemID').size()-1
    return len(tot), chi.sum()/nb[chi.index].sum()
def pairs(df,name,maxper=60):
    c=df[df.clicked==1][['user_id','itemID','b','day','h']].reset_index(drop=True)
    n=c.groupby('user_id').size(); c=c[c.user_id.isin(n[n>=2].index)]
    c=c.groupby('user_id').head(maxper)
    m=c.reset_index().merge(c.reset_index(),on='user_id'); m=m[m.level_0 if False else m['index_x']<m['index_y']]
    same=(m.itemID_x==m.itemID_y)
    sb=(m.b_x==m.b_y); dd=(m.day_x!=m.day_y)
    r={}
    r['same_bucket_diffday']=(same[sb&dd].mean(),(sb&dd).sum())
    r['diff_bucket_diffday']=(same[~sb&dd].mean(),(~sb&dd).sum())
    r['same_bucket_sameday']=(same[sb&~dd].mean(),(sb&~dd).sum())
    r['all']=(same.mean(),len(m))
    print(name,'pairs P(same item):',{k:(round(a,5),n) for k,(a,n) in r.items()})
def summ(df,name):
    print('==',name,'rows',len(df),'events',df.event_id.nunique(),'CTR',round(df.clicked.mean(),4),'users',df.user_id.nunique(),'items',df.itemID.nunique(),'days',df.day.nunique())
    print(' CTR by hour',(df.groupby('h').clicked.mean()*100).round(2).tolist())
    print(' CTR by wd',(df.groupby('wd').clicked.mean()*100).round(2).to_dict())
    print(' exposures by hour %',(df.groupby('h').size()/len(df)*100).round(1).tolist())
    print(' item disp (n items, chi2/df):',disp(df))
    ic=df.groupby('itemID').clicked.agg(['mean','count']); ic=ic[ic['count']>=200]
    print(' item CTR spread: p5,50,95,max',ic['mean'].quantile([.05,.5,.95,1]).round(3).tolist(),'n',len(ic),'exp/item median',ic['count'].median())
    ev=df.groupby('event_id').clicked.max(); print(' event click rate',round(ev.mean(),4))
    ua=df.groupby('user_id').event_id.nunique(); print(' events/user q',ua.quantile([.1,.5,.9,1]).tolist())
    uc=df.groupby('user_id').clicked.sum(); print(' clicks/user q',uc.quantile([.1,.5,.9,.99,1]).tolist(),'frac users 0 clicks',round((uc==0).mean(),3))
    pairs(df,name)
for r in ['3','1']:
    p=H+f"phase-2-round-{r}-input/feedback_long."+('parquet' if r=='3' else 'csv')
    df=pd.read_parquet(p) if r=='3' else pd.read_csv(p)
    df['itemID']=df.itemID.astype(object); df['user_id']=df.user_id.astype(object); df=prep(df); summ(df,'R'+r)
    # catalogue
    cat=pd.read_csv(H+f"phase-2-round-{r}-input/catalog.csv")
    print(' catalog',len(cat),cat.describe(include='all').loc[['min','max']].to_dict() if False else (cat.valid_from.min(),cat.valid_from.max(),cat.valid_to.min(),cat.valid_to.max()))
    cat['valid_from']=pd.to_numeric(cat.valid_from,errors='coerce');cat['valid_to']=pd.to_numeric(cat.valid_to,errors='coerce')
    print(' feedback ts range',df.timestamp.min(),df.timestamp.max(),'items in cat',df.itemID.isin(cat.itemID).mean())
    d=df.merge(cat,on='itemID',how='left'); 
    v=((d.timestamp>=d.valid_from)|d.valid_from.isna())&((d.timestamp<=d.valid_to)|d.valid_to.isna()); print(' exposures within validity',round(v.mean(),4))
    # age since valid_from
    d['age']=(d.timestamp-d.valid_from)/3600; print(' CTR by age h bucket',d.groupby(pd.cut(d.age,[-1e9,0,6,24,72,1e9])).clicked.agg(['mean','count']).round(4).to_dict('index'))
    if r=='1':
        lb=prep(pd.read_csv(H+"phase-2-round-1-labels.csv")); summ(lb,'R1labels')
        print(' label ts range',lb.timestamp.min(),lb.timestamp.max())
    else:
        xp=pd.read_parquet(H+"phase-2-round-3-input/x_pred.parquet"); xp=prep(xp)
        print('XPRED rows',len(xp),'users',xp.user_id.nunique(),'ts',xp.timestamp.min(),xp.timestamp.max(),'fb ts',df.timestamp.min(),df.timestamp.max())
        print(' x hour %',(xp.groupby('h').size()/len(xp)*100).round(1).tolist()); print(' fb hour %',(df.groupby('h').size()/len(df)*100).round(1).tolist())
        print(' x wd',xp.groupby('wd').size().to_dict(),'fb wd',df.groupby('wd').size().to_dict())
        g=xp.groupby('user_id'); print(' rows/user',g.size().describe()[['min','50%','max']].tolist(),'distinct hours/user q',g.h.nunique().quantile([.1,.5,.9]).tolist(),'distinct buckets',g.b.nunique().quantile([.1,.5,.9]).tolist(),'distinct days',g.day.nunique().quantile([.1,.5,.9]).tolist())
        print(' user ts span h median',((g.timestamp.max()-g.timestamp.min())/3600).median(), 'users in fb',xp.user_id.drop_duplicates().isin(df.user_id).mean())
