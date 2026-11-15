from evallib import *
from pseudo import lab,T0
def dl(c,rows=None):
    a=pick(c,base(c,.2,.2)); b=pick(c,base(c,.1,.1))
    a=a[a.clk==1].set_index("rowid"); b=b[b.clk==1].set_index("rowid")
    return a.assign(dd=a.y-b.y.reindex(a.index), ch=a.itemID!=b.itemID.reindex(a.index))
c=pd.read_parquet("ps_0.parquet"); a=dl(c)
print("cut0: (m.2 - m.1) net hits by k x hour-bucket (sum, n)")
a["hb"]=pd.cut(a.hrs,[0,12,24,36,60,120],include_lowest=True); a["kb"]=pd.cut(a.k,[-1,0,1,2,4,7,15])
print(a.pivot_table(index="kb",columns="hb",values="dd",aggfunc="sum",observed=True).fillna(0).astype(int))
print(a.pivot_table(index="kb",columns="hb",values="dd",aggfunc="size",observed=True).fillna(0).astype(int))
for d in (0.5,1,1.5,2):
    import pseudo
    cut=T0+int(d*86400)
    cc,ev=pseudo.build(cut,T0+432000)
    nr2=lab[(lab.timestamp>=T0)&(lab.timestamp<cut)].groupby("user_id").event_id.nunique()
    a=dl(cc); a["nr2"]=a.user_id.map(nr2).fillna(0); a=a[a.hrs<36]
    a["nb"]=pd.cut(a.nr2,[-1,0,1,2,4,6,20])
    print(f"cut {d}: first 36h after cut, (m.2 - m.1) net hits by #r2 events user had before cut:", {str(k):(int(v['sum']),int(v['size'])) for k,v in a.groupby('nb',observed=True).dd.agg(['sum','size']).iterrows()})
    a["kb"]=pd.cut(a.k,[-1,0,1,2,4,15])
    print("    by rows since cut k:", {str(k):(int(v['sum']),int(v['size'])) for k,v in a.groupby('kb',observed=True).dd.agg(['sum','size']).iterrows()})
