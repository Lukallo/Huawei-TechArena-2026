# builds per-slate-entry table with classes vs user state at round start
import pickle, numpy as np, pandas as pd, collections, sys
D=pickle.load(open('base.pkl','rb'))
def build(r):
    d=D[r]; W=d['W']; FB=d['FB']; cat=d['cat']
    CV=dict(zip(cat.itemID,zip(cat.valid_from,cat.valid_to)))
    R1=1736380800  # start of round 1
    U=collections.defaultdict(lambda: dict(c=collections.Counter(),cp=collections.Counter(),c1=collections.Counter(),last={},sh=collections.Counter(),shl={},nev=0,lastev=None,first={}))
    gclk=collections.Counter(); gsh=collections.Counter(); gclk1=collections.Counter(); gsh1=collections.Counter()
    for e in sorted(FB,key=lambda e:e['timestamp']):
        u=U[e['user_id']]; t=e['timestamp']; u['nev']+=1; u['lastev']=e
        for it in e['displayed_items']:
            u['sh'][it]+=1; u['shl'][it]=t; gsh[it]+=1
            if t>=R1: gsh1[it]+=1
        ci=e['clicked_item']
        if ci:
            u['c'][ci]+=1; u['last'][ci]=t; u['first'].setdefault(ci,t); gclk[ci]+=1
            (u['c1'] if t>=R1 else u['cp'])[ci]+=1
            if t>=R1: gclk1[ci]+=1
    xp=d['xp']
    rows=[]
    for i,(rowid,uid,t,ours,items,clicked) in enumerate(zip(xp.rowid,xp.user_id,xp.timestamp,xp.ours,xp['items'],xp.clicked)):
        u=U.get(uid)
        val=lambda it: (it in CV and CV[it][0]<=t<CV[it][1])
        pc=[] 
        if u: pc=[it for it in u['c'] if val(it)]
        # rank by count, tie recency
        rk=sorted(pc,key=lambda it:(-u['c'][it],-u['last'][it]))
        rrec=sorted(pc,key=lambda it:-u['last'][it])
        for it in items:
            a=dict(row=i,uid=uid,t=t,item=it,ns=len(items),win=int(it==clicked),clk=isinstance(clicked,str),ours=int(it==ours),
                   known=int(u is not None),npc=len(pc),nev=u['nev'] if u else 0)
            if u and it in u['c']:
                a.update(cnt=u['c'][it],cp=u['cp'][it],c1=u['c1'][it],crank=rk.index(it)+1 if it in pc else -1,rrank=rrec.index(it)+1 if it in pc else -1,
                         age=t-u['last'][it],top_cnt=u['c'][rk[0]] if rk else 0, inlast=int(it==u['lastev']['clicked_item']))
            a['shown']=u['sh'][it] if u else 0
            a['gclk']=gclk[it]; a['gsh']=gsh[it]; a['gclk1']=gclk1[it]; a['gsh1']=gsh1[it]
            a['vf']=CV[it][0] if it in CV else -1; a['vt']=CV[it][1] if it in CV else -1
            rows.append(a)
    E=pd.DataFrame(rows)
    return E,U
if __name__=='__main__':
    for r in (2,1):
        E,U=build(r); E.to_parquet(f'ent{r}.parquet'); print(r,len(E))
