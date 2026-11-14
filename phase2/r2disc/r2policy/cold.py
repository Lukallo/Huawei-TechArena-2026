import pandas as pd, numpy as np, collections, warnings
warnings.filterwarnings('ignore')
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800; ev=pd.read_pickle('ev.pkl')
cat=pd.read_csv(I+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
print('catalog: valid_to>=R1 end',(cat.valid_to>=R0+5*86400).mean(),' valid whole window',((cat.valid_from<=R0)&(cat.valid_to>=R0+5*86400)).mean())
# users with zero clicks through whole history
z=[u for u,E in ev.items() if not any(e[2] for e in E)]; zp=[u for u,E in ev.items() if not any(e[2] for e in E if e[3]==0)]
print('users zero clicks pre-round',len(zp),' zero clicks pre+R1',len(z))
# pre-round clicked items: in catalogue? valid at round rows?
pcl={e[2] for E in ev.values() for e in E if e[2] and e[3]==0}; r1cl={e[2] for E in ev.values() for e in E if e[2] and e[3]==1}
print('pre-round clicked items',len(pcl),'in R1 catalog',np.mean([i in vf for i in pcl]),'valid to R1 end',np.mean([vt.get(i,0)>=R0+5*86400 for i in pcl]))
print('R1 clicked items',len(r1cl),'valid_to >= R1 end',np.mean([vt.get(i,0)>=R0+5*86400 for i in r1cl]),' share of R1 clicks on items valid at R1 end',np.mean([vt.get(e[2],0)>=R0+5*86400 for E in ev.values() for e in E if e[2] and e[3]==1]))
rng=np.random.default_rng(0)
for Td in [0.5,1.0,2.0,3.0]:
    T=R0+int(Td*86400)
    cl=collections.Counter(); ap=collections.Counter(); apc=collections.Counter(); clr=collections.Counter(); cl_cold=collections.Counter(); ap_cold=collections.Counter()
    cold=set()
    for u,E in ev.items():
        H=[e for e in E if e[0]<T]
        if not any(e[2] for e in H): cold.add(u)
    for u,E in ev.items():
        for e in E:
            if e[0]>=T: break
            if e[2]:
                cl[e[2]]+=1
                for it in e[1]: apc[it]+=1
                if e[3]: clr[e[2]]+=1
                if e[3] and u in zp:
                    cl_cold[e[2]]+=1
                    for it in e[1]: ap_cold[it]+=1
    def best(score,ts,k=1):
        for it,_ in score:
            if vf.get(it,9e18)<=ts<vt.get(it,0): return it
    s_cnt=sorted(cl.items(),key=lambda x:-x[1])[:300]
    s_r1=sorted(clr.items(),key=lambda x:-x[1])[:300]
    s_ws=sorted(((i,(cl[i]+1)/(apc[i]+10)) for i in apc),key=lambda x:-x[1])[:300]
    s_wsc=sorted(((i,(cl_cold[i]+1)/(ap_cold[i]+10)) for i in ap_cold),key=lambda x:-x[1])[:300]
    s_cc=sorted(cl_cold.items(),key=lambda x:-x[1])[:300]
    rows=[]
    for u in cold:
        for e in ev[u]:
            if e[0]>=T and e[2]:
                r=dict(u=u,ours=(e[5]==e[2]),ours_on=e[5] in e[1])
                for nm,s in [('most_clicked',s_cnt),('most_clicked_r1',s_r1),('winshare',s_ws),('winshare_coldusers',s_wsc),('most_clicked_coldusers',s_cc)]:
                    b=best(s,e[0]); r[nm]=(b==e[2]); r[nm+'_on']=b in e[1]
                rows.append(r)
    x=pd.DataFrame(rows)
    print(f'T={Td}: cold users {len(cold)}, clicked test rows {len(x)}')
    for nm in ['ours','most_clicked','most_clicked_r1','winshare','winshare_coldusers','most_clicked_coldusers']:
        g=x.groupby('u').agg(w=(nm,'sum'),o=(nm+'_on','sum'),n=(nm,'size')).values
        bs=[(lambda s:s[0]/s[2])(g[rng.integers(0,len(g),len(g))].sum(0)) for _ in range(300)]
        print(f'   {nm:24s} on-slate {x[nm+"_on"].mean()*100:5.1f}  os_score {x[nm].sum()/max(x[nm+"_on"].sum(),1)*100:5.1f}  LB {x[nm].mean()*100:5.1f} (se {np.std(bs)*100:.1f})')
