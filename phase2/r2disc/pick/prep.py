# builds past-click candidate table with extra features for emulated round 2 (history < T, test = clicked R1 rows >= T)
import pandas as pd, numpy as np, collections, hashlib, sys
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv(I+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
def build(Td):
    T=R0+int(Td*86400)
    # global item stats from history
    g=collections.defaultdict(lambda:[0,0,0,0,0,0])  # show_pre, clk_pre, show_r1, clk_r1, show_r1_clickedslates, users
    for u,E in ev.items():
        for (ts,sl,c,r1,_,_) in E:
            if ts>=T: break
            for it in sl:
                x=g[it]; x[0+2*r1]+=1
                if c==it: x[1+2*r1]+=1
                if r1 and c is not None: x[4]+=1
    nr1=sum(1 for E in ev.values() for e in E if e[0]<T and e[3]); 
    rows=[]
    for u,E in ev.items():
        H=[e for e in E if e[0]<T]; Te=[e for e in E if e[0]>=T and e[2] is not None]
        if not Te: continue
        clk=[(e[0],e[2],e[3]) for e in H if e[2]]
        if not clk: continue
        st={}
        n_r1=sum(e[3] for e in H); n_r1c=sum(1 for e in H if e[3] and e[2])
        for (ts,sl,c,r1,_,ours) in H:
            for it in sl:
                d=st.setdefault(it,dict(nshow=0,nclk=0,nshow_r1=0,nclk_r1=0,last_clk=0,first_clk=0,lost_to=0,skip_after=0,ours_r1=0,szsum=0.0,tods=[],shown_r1c=0,solo=0))
                d['nshow']+=1; d['nshow_r1']+=r1
                if r1 and ours==it: d['ours_r1']+=1
                if r1 and c is not None: d['shown_r1c']+=1
                if c==it:
                    d['nclk']+=1; d['nclk_r1']+=r1; d['last_clk']=ts; d['skip_after']=0; d['szsum']+=len(sl); d['tods'].append(ts%86400)
                    if not d['first_clk']: d['first_clk']=ts
                else:
                    if d['nclk']>0: d['skip_after']+=1
                    if c is not None: d['lost_to']+=1
        seq=[c for _,c,_ in clk]
        streak=1
        while streak<len(seq) and seq[-1-streak]==seq[-1]: streak+=1
        last5=collections.Counter(seq[-5:]); last3=collections.Counter(seq[-3:]); last10=collections.Counter(seq[-10:])
        lastc=sorted([(d['last_clk'],it) for it,d in st.items() if d['nclk']>0],reverse=True); rr={it:k for k,(_,it) in enumerate(lastc)}
        # last event (any) outcome
        last_ev=H[-1]
        for (ts,sl,c,r1,rowid,ours) in Te:
            sls=set(sl); tod=ts%86400
            for it,d in st.items():
                if d['nclk']==0 or not (vf.get(it,9e18)<=ts<vt.get(it,0)): continue
                gi=g[it]
                todn=sum(1 for t in d['tods'] if min(abs(t-tod),86400-abs(t-tod))<=3*3600)
                rows.append((rowid,u,ts,it,it in sls,c==it,len(sl),d['nshow'],d['nclk'],d['nshow_r1'],d['nclk_r1'],(T-d['last_clk'])/86400,(T-d['first_clk'])/86400,
                    d['lost_to'],d['skip_after'],d['ours_r1'],d['shown_r1c'],d['szsum']/d['nclk'],todn,rr[it],streak if seq[-1]==it else 0,last3[it],last5[it],last10[it],
                    len(seq),n_r1,n_r1c,len(rr),int(last_ev[2]==it),int(it in last_ev[1]),gi[0],gi[1],gi[2],gi[3],gi[4],(ts-T)/86400,ours==it))
    df=pd.DataFrame(rows,columns='rowid user ts item on_slate won size nshow nclk nshow_r1 nclk_r1 age_clk age_first lost_to skip_after ours_r1 shown_r1c avg_sz_won todn rrank streak l3 l5 l10 u_ncl u_nr1 u_nr1c u_nitems lastev_clk lastev_shown g_show_pre g_clk_pre g_show_r1 g_clk_r1 g_show_r1c dt ours_now'.split())
    df['half']=df.user.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
    df['T']=Td; df['g_nr1']=nr1
    return df
for Td in [2.0,3.0,4.0]:
    df=build(Td); df.to_pickle(f'c_T{Td}.pkl'); print(Td,df.shape,df.rowid.nunique(),df.groupby('rowid').size().mean())
