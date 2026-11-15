import sys; sys.path.insert(0, r"C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst")
import score_warm as sw, numpy as np, pandas as pd
D=sw.data(); w=D['warm']; w=w[w.day<=3].reset_index(drop=True); H,V=D['hist'],D['valid']
print('rows',len(w),'users',w.user_id.nunique(), 'slate size', w.slate.map(len).mean())
def ms(st):
    c,s,since=st[0],st[1],st[2]; num=c-0.1*(s-c); return num/(1+0.1*since) if num>0 else num
rec=[]
for u,t,ci,sl,ref in zip(w.user_id,w.timestamp,w.ci,w.slate,w.ref):
    h=H[u]; st=h.stats
    cand=sorted([(ms(v),v[4],i) for i,v in st.items() if v[0]>0 and V(i,t)],reverse=True)
    items=[x[2] for x in cand]
    rk=items.index(ci) if ci in items else -1
    kind='pastclick' if rk>=0 else ('shown_noclick' if ci in st else 'never_shown')
    nsl=sum(1 for i in items if i in sl)
    rec.append(dict(n=len(items),rk=rk,kind=kind,on=ref in sl,hit=ref==ci,sc=cand[0][0],nsl=nsl,nev=len(h.events),
        gap=(cand[0][0]-cand[1][0]) if len(cand)>1 else 9, c=st[ref][0], s=st[ref][1], since=st[ref][2],
        age=(t-st[ref][3])/86400, second_on=(items[1] in sl) if len(items)>1 else False, second_hit=(items[1]==ci) if len(items)>1 else False))
r=pd.DataFrame(rec)
print('hit',r.hit.mean(),'on',r.on.mean(),'hit|on',r.hit[r.on].mean())
print(r.kind.value_counts(normalize=True))
print('rank of winner', r.rk.value_counts(normalize=True).sort_index().head(8).round(3).to_dict())
print('n cands on slate', r.nsl.value_counts(normalize=True).sort_index().head(8).round(3).to_dict())
print('by ncand'); print(r.groupby(pd.cut(r.n,[0,1,2,3,5,8,15,1000])).agg(n=('hit','size'),hit=('hit','mean'),on=('on','mean'),sec=('second_hit','mean')).round(3))
print('by score'); print(r.groupby(pd.qcut(r.sc,10,duplicates='drop')).agg(n=('hit','size'),hit=('hit','mean'),on=('on','mean'),sec=('second_hit','mean'),past=('rk',lambda x:(x>=0).mean())).round(3))
print('by age days'); print(r.groupby(pd.cut(r.age,[0,1,3,7,14,30,60,1000])).agg(n=('hit','size'),hit=('hit','mean'),on=('on','mean'),sec=('second_hit','mean')).round(3))
print('by since'); print(r.groupby(pd.cut(r.since,[-1,0,1,2,4,8,1000])).agg(n=('hit','size'),hit=('hit','mean'),on=('on','mean'),sec=('second_hit','mean')).round(3))
print('by gap'); print(r.groupby(pd.qcut(r.gap,8,duplicates='drop')).agg(n=('hit','size'),hit=('hit','mean'),on=('on','mean'),sec=('second_hit','mean'),son=('second_on','mean')).round(3))
print('off-slate rows: winner kind'); print(r[~r.on].kind.value_counts(normalize=True).round(3).to_dict(), 'rk', r[~r.on].rk.value_counts(normalize=True).sort_index().head(5).round(3).to_dict())
# history span
ts=np.array([e[0] for h in H.values() for e in h.events]); print('hist days span',(ts.max()-ts.min())/86400,'events',len(ts),'last',(sw.R2_START-ts.max())/86400)
print('nev quantiles',r.nev.quantile([.1,.5,.9]).to_dict())
