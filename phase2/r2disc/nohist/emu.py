# time-split emulation: history = everything < T ; test = R1 rows >= T. HIT rule vs lane A / shipped rule.
import pandas as pd, numpy as np, collections, warnings, sys
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I1='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
c1=pd.read_csv(I1+'catalog.csv'); vf=dict(zip(c1.itemID,c1.valid_from)); vt=dict(zip(c1.itemID,c1.valid_to))
valid=lambda i,t: vf.get(i,9e18)<=t<vt.get(i,0)
nopre={u for u,E in ev.items() if not any(e[3]==0 for e in E)}
rng=np.random.default_rng(1)
def hitlist(T,N,a,only_first=True,r1only=True):
    app=collections.Counter(); win=collections.Counter()
    for u,E in ev.items():
        ns=collections.Counter(); nc=collections.Counter()
        for e in E:
            if e[0]>=T: break
            if e[2] and (e[3] or not r1only):
                for it in e[1]:
                    if nc[it]==0 and (ns[it]==0 or not only_first):
                        app[it]+=1; win[it]+=(e[2]==it)
            for it in e[1]: ns[it]+=1
            if e[2]: nc[e[2]]+=1
    m=sum(win.values())/max(sum(app.values()),1)
    sc={i:(win[i]+a*m)/(app[i]+a) for i in app if app[i]>=N}
    return sorted(sc.items(),key=lambda x:-x[1]),app,win
def run(Td,N=30,a=20,maxps=0,verbose=True):
    T=R0+int(Td*86400); hl,app,win=hitlist(T,N,a)
    if verbose: print(f'T={Td} hit list top6:',[(i[4:10],round(s,3),app[i],win[i]) for i,s in hl[:6]])
    rows=[]
    for u,E in ev.items():
        H=[e for e in E if e[0]<T]; ns=collections.Counter(); nc=collections.Counter(); lc={}
        for e in H:
            for it in e[1]: ns[it]+=1
            if e[2]: nc[e[2]]+=1; lc[e[2]]=e[0]
        for e in E:
            if e[0]<T or not e[3]: continue
            t=e[0]
            vc=[(nc[i],lc[i],i) for i in nc if valid(i,t)]
            if u in nopre: seg='new'; seen=collections.Counter(); clk=collections.Counter()   # treat as brand new: ignore own history
            else:
                seen=ns; clk=nc
                seg='noclick' if not nc else ('expired' if not vc else 'warm%d'%min(max(vc)[0],4))
            ship=max(vc)[2] if (vc and seg!='new') else e[5]
            hit=None; hit_any=None
            for i,s in hl:
                if not valid(i,t): continue
                if hit_any is None: hit_any=i
                if clk[i]>0 or seen[i]<=maxps: hit=i; break
            if hit is None: hit=e[5]
            rows.append((u,t,seg,e[2] is not None,len(e[1]),ship in e[1],ship==e[2],e[5]==e[2],hit in e[1],hit==e[2],hit_any in e[1],hit_any==e[2],hit==ship))
    return pd.DataFrame(rows,columns='u t seg clicked size ship_on ship_w laneA_w hit_on hit_w hany_on hany_w same'.split())
def rep(x,Td):
    out=[]
    for seg,g in x.groupby('seg'):
        c=g[g.clicked]; on=c[c.hit_on&~c.same]
        # paired diff on on-slate rows, user bootstrap
        us=on.groupby('u').agg(d=('hit_w','sum'),b=('ship_w','sum'),n=('hit_w','size')).values
        if len(us)>5:
            bs=np.array([(lambda s:(s[0]-s[1])/s[2])(us[rng.integers(0,len(us),len(us))].sum(0)) for _ in range(400)]).std()*100
        else: bs=np.nan
        out.append(dict(T=Td,seg=seg,rows=len(g),clicked=len(c),base_score=c.ship_w.mean()*100,hit_onslate_pct=(c.hit_on).mean()*100,n_on=len(on),hit_os_score=on.hit_w.mean()*100,base_on_same_rows=on.ship_w.mean()*100,d=(on.hit_w.mean()-on.ship_w.mean())*100,se=bs,hit_LB=c.hit_w.mean()*100,click_rate_on=g[g.hit_on&~g.same].clicked.mean()*100,click_rate_off=g[~g.hit_on].clicked.mean()*100))
    print(pd.DataFrame(out).round(1).to_string(index=False))
if __name__=='__main__':
    for maxps in [0,1,99]:
        print('=== HIT rule: best first-exposure win-share item (>=30 clicked first exposures before T), valid, shown to user <= %d times w/o click (base = shipped rule for warm, lane A otherwise)'%maxps)
        for Td in [2.0,3.0,4.0]:
            x=run(Td,maxps=maxps,verbose=(maxps==0)); rep(x,Td)
