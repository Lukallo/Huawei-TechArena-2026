# builds candidate table for emulated round 2: history = pre-round + R1 events < T ; test = R1 rows >= T
import pandas as pd, numpy as np, json, sys, collections
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800
j=pd.read_pickle(S+'labels_r1/joined.pkl')
cat=pd.read_csv(I+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
ev=collections.defaultdict(list)  # user -> (ts, slate, click, is_r1)
for l in open(I+'feedback.jsonl'):
    e=json.loads(l); ev[e['user_id']].append((e['timestamp'],tuple(e['displayed_items']),e['clicked_item'],0,None,None))
for r in j.itertuples():
    c=r.clicked_item if isinstance(r.clicked_item,str) else None
    ev[r.user_id].append((r.timestamp,tuple(r.slate),c,1,r.rowid,r.ours_sf))
for u in ev: ev[u].sort(key=lambda x:x[0])
def build(Tday):
    T=R0+int(Tday*86400); rows=[]
    for u,E in ev.items():
        H=[e for e in E if e[0]<T]; Te=[e for e in E if e[0]>=T]
        st={}
        nev=len(H); ncl=sum(1 for e in H if e[2]); 
        clicks_seq=[(e[0],e[2]) for e in H if e[2]]
        for k,(ts,sl,c,r1,_,_) in enumerate(H):
            for it in sl:
                d=st.setdefault(it,dict(nshow=0,nclk=0,nshow_r1=0,nclk_r1=0,last_show=0,last_clk=0,first_clk=0,skip_after=0,lost_to=0,last_out=-1,sum_inv=0.0,sum_inv_sz=0.0))
                d['nshow']+=1; d['nshow_r1']+=r1; d['last_show']=ts; d['sum_inv']+=1/len(sl)
                if c==it:
                    d['nclk']+=1; d['nclk_r1']+=r1; d['last_clk']=ts; d['skip_after']=0; d['last_out']=1
                    if not d['first_clk']: d['first_clk']=ts
                else:
                    d['last_out']=0
                    if d['nclk']>0: d['skip_after']+=1
                    if c is not None: d['lost_to']+=1
        # recency rank among clicked items
        lastc=sorted([(d['last_clk'],it) for it,d in st.items() if d['nclk']>0],reverse=True)
        rrank={it:k for k,(_,it) in enumerate(lastc)}
        for (ts,sl,c,r1,rowid,ours) in Te:
            sls=set(sl)
            for it,d in st.items():
                if not (vf.get(it,9e18)<=ts<vt.get(it,0)): continue
                rows.append((rowid,u,ts,it,d['nshow'],d['nclk'],d['nshow_r1'],d['nclk_r1'],d['last_show'],d['last_clk'],d['first_clk'],d['skip_after'],d['lost_to'],d['last_out'],d['sum_inv'],rrank.get(it,-1),nev,ncl,len(st),it in sls,c==it,c is not None,len(sl),ours))
    df=pd.DataFrame(rows,columns='rowid user ts item nshow nclk nshow_r1 nclk_r1 last_show last_clk first_clk skip_after lost_to last_out sum_inv rrank u_nev u_ncl u_nitems on_slate won row_clicked slate_size ours'.split())
    df['T']=T
    return df
for Td in [4.0]:
    df=build(Td); df.to_pickle(f'cand_T{Td}.pkl'); print(Td,df.shape, df.rowid.nunique(), (df.nclk>0).mean())
pd.to_pickle(dict(ev),'ev.pkl')
