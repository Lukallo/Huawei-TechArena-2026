import pandas as pd, numpy as np, collections, warnings
warnings.filterwarnings('ignore'); pd.set_option('display.width',250)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I1='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'; I2='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/'
R0=1736380800; R1=1736812800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
c1=pd.read_csv(I1+'catalog.csv'); vf=dict(zip(c1.itemID,c1.valid_from)); vt=dict(zip(c1.itemID,c1.valid_to))
c2=pd.read_csv(I2+'catalog.csv'); vf2=dict(zip(c2.itemID,c2.valid_from)); vt2=dict(zip(c2.itemID,c2.valid_to))
E_='itm_ec1704e050af0e1a5138d716efb34042'; G_='itm_80aaf0c7b07f6e4f37baa26c3e94ad'
G_=[i for i in c2.itemID if i.startswith('itm_80aaf0')][0]; A_=[i for i in c2.itemID if i.startswith('itm_034de9')][0]; B_=[i for i in c2.itemID if i.startswith('itm_26ec35')][0]
nopre={u for u,E in ev.items() if not any(e[3]==0 for e in E)}
rows=[]; srows=[]
for u,E in ev.items():
    ns=collections.Counter(); nc=collections.Counter(); lc={}; k=0
    for e in E:
        if e[3]:
            k+=1; t=e[0]
            vc=[(nc[i],lc[i],i) for i in nc if vf.get(i,9e18)<=t<vt.get(i,0)]
            seg='new' if u in nopre else ('noclick' if not nc else ('expired' if not vc else 'warm%d'%min(max(vc)[0],4)))
            ship=max(vc)[2] if vc else e[5]
            srows.append((u,seg,k,e[2] is not None,len(e[1]),ship in e[1],ship==e[2],A_ in e[1],e[2]==A_,e[2]==B_,E_ in e[1],G_ in e[1]))
            for h,nm in [(E_,'ec1704'),(G_,'80aaf0')]:
                if h in e[1]: rows.append((u,seg,k,nm,min(ns[h],2),min(nc[h],1),e[2] is not None,e[2]==h,ship==e[2],ship==h,len(e[1])))
        for it in e[1]: ns[it]+=1
        if e[2]: nc[e[2]]+=1; lc[e[2]]=e[0]
h=pd.DataFrame(rows,columns='u seg k item ps pc clicked won ship_w same size'.split()); s=pd.DataFrame(srows,columns='u seg k clicked size ship_on ship_w A_on A_w B_w E_on G_on'.split())
print('R1 rows by segment (state just before row, in-round history included): share, click rate, shipped/laneA win share of clicked')
print(s.groupby('seg').agg(rows=('k','size'),click=('clicked','mean')).join(s[s.clicked].groupby('seg').agg(base_w=('ship_w','mean'),base_on=('ship_on','mean'))).round(3).T.to_string())
hh=h[~h.same]
t=hh.groupby(['item','seg','pc','ps']).agg(n=('won','size'),ctr=('won','mean'),c=('clicked','sum'),w=('won','sum'),basew=('ship_w','sum'),size=('size','mean'))
t['hit_wr']=t.w/t.c; t['base_wr_same_rows']=t.basew/t.c
print('hit items when on slate (not the shipped pick): by segment, prior clicks pc, prior shows ps(2=2+)'); print(t[t.c>=8].round(3).to_string())
# new users: by k: click rate, A win share, B(ours) win share, on rows without hit items
n=s[(s.seg=='new')]
kb=pd.cut(n.k,[0,1,2,3,4,6,9,12,15])
print('new users by k: rows, click rate, A share, ours(B) share'); print(pd.concat([n.groupby(kb).agg(rows=('k','size'),click=('clicked','mean'),size=('size','mean')),n[n.clicked].groupby(kb[n.clicked]).agg(A=('A_w','mean'),B=('B_w','mean'))],axis=1).round(3).T.to_string())
# round-2 exposure state of hits
ev2=pd.read_pickle('ev2.pkl'); xp=pd.read_pickle('xp2.pkl')
st={}
for u,E in ev2.items():
    d={}
    for nm,hid in [('E',E_),('G',G_)]:
        d[nm+'s']=sum(1 for e in E if hid in e[1]); d[nm+'c']=sum(1 for e in E if e[2]==hid)
    cl=collections.Counter(e[2] for e in E if e[2]); d['top']=max(cl.values()) if cl else 0
    st[u]=d
xp['Es']=[st.get(u,{}).get('Es',0) for u in xp.user_id]; xp['Ec']=[st.get(u,{}).get('Ec',0) for u in xp.user_id]; xp['Gs']=[st.get(u,{}).get('Gs',0) for u in xp.user_id]; xp['Gc']=[st.get(u,{}).get('Gc',0) for u in xp.user_id]
print('R2 rows: prior shows of ec1704',xp.Es.clip(upper=3).value_counts(normalize=True).sort_index().round(3).to_dict(),'clicked>0',(xp.Ec>0).mean().round(3))
print('R2 rows: prior shows of 80aaf0',xp.Gs.clip(upper=3).value_counts(normalize=True).sort_index().round(3).to_dict(),'clicked>0',(xp.Gc>0).mean().round(3))
print('validity R2 (days from start): ec1704',(vf2[E_]-R1)/86400,(vt2[E_]-R1)/86400,' 80aaf0',(vf2[G_]-R1)/86400,(vt2[G_]-R1)/86400,' A',(vt2[A_]-R1)/86400,' B',(vt2[B_]-R1)/86400)
xp['k']=xp.groupby('user_id').timestamp.rank(method='first'); xp['Ev']=xp.timestamp<vt2[E_]
print('R2 share of rows with ec1704 valid',xp.Ev.mean().round(3),' by k:',xp.groupby('k').Ev.mean().round(2).to_dict())
# warm1 share in R2: top valid item clicked exactly once
def topvalid(u,t):
    E=ev2.get(u); 
    if not E: return -1
    cl=collections.Counter(e[2] for e in E if e[2]); v=[c for i,c in cl.items() if vf2.get(i,9e18)<=t<vt2.get(i,0)]
    return max(v) if v else 0
xp['tv']=[topvalid(u,t) for u,t in zip(xp.user_id,xp.timestamp)]
print('R2 rows by top valid click count (-1 new user, 0 none):',xp.tv.clip(upper=4).value_counts(normalize=True).sort_index().round(4).to_dict())
xp.to_pickle('xp2.pkl')
