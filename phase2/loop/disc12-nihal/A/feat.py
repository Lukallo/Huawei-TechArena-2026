import pandas as pd,numpy as np,time
d='C:/Users/reddy/OneDrive/Desktop/Huawei/phase-2-round-3-input/'
f=pd.read_parquet(d+'feedback_long.parquet')
f['pos']=f.groupby('event_id').cumcount().astype('int8')
f['u']=pd.factorize(f.user_id)[0]; f['i']=pd.factorize(f.itemID)[0]; f['e']=pd.factorize(f.event_id)[0]
f=f.sort_values(['u','timestamp','e','pos'],kind='stable').reset_index(drop=True)
U=f.u.to_numpy();T=f.timestamp.to_numpy();I=f.i.to_numpy();C=f.clicked.to_numpy();E=f.e.to_numpy()
n=len(f)
uidx=np.zeros(n,np.int16);ucl=np.zeros(n,np.int16);dt_ev=np.full(n,-1.);dt_ucl=np.full(n,-1.)
pcn=np.zeros(n,np.int8);pc_dt=np.full(n,-1.);pc_rank=np.zeros(n,np.int8);ndist=np.zeros(n,np.int16)
psh=np.zeros(n,np.int8);sh_since=np.zeros(n,np.int8);dt_sh=np.full(n,-1.);prev_click_item=np.full(n,-1,np.int32)
ush=np.zeros(n,np.int32)
t0=time.time()
k=0
while k<n:
    u=U[k]; j=k
    lastclick={}; ccount={}; shows={}; shsince={}; lastshow={}
    idx=0; ncl=0; tlast_ev=None; tlast_cl=None; lastitem=-1
    while j<n and U[j]==u:
        # event block (same e)
        m=j
        while m<n and E[m]==E[j]: m+=1
        t=T[j]
        # rank order of past clicks
        order=sorted(lastclick,key=lambda x:-lastclick[x]) if lastclick else []
        for r in range(j,m):
            it=I[r]
            uidx[r]=idx; ucl[r]=ncl; ndist[r]=len(lastclick); prev_click_item[r]=lastitem
            if tlast_ev is not None: dt_ev[r]=t-tlast_ev
            if tlast_cl is not None: dt_ucl[r]=t-tlast_cl
            if it in lastclick:
                pcn[r]=ccount[it]; pc_dt[r]=t-lastclick[it]; pc_rank[r]=order.index(it)+1; sh_since[r]=shsince.get(it,0)
            psh[r]=min(shows.get(it,0),100)
            if it in lastshow: dt_sh[r]=t-lastshow[it]
        for r in range(j,m):
            it=I[r]; lastshow[it]=t
            if C[r]:
                lastclick[it]=t; ccount[it]=ccount.get(it,0)+1; shsince[it]=0; ncl+=1; tlast_cl=t; lastitem=it
            else:
                shows[it]=shows.get(it,0)+1
                if it in shsince: shsince[it]+=1
        tlast_ev=t; idx+=1; j=m
    k=j
print(time.time()-t0)
for nm in 'uidx ucl dt_ev dt_ucl pcn pc_dt pc_rank ndist psh sh_since dt_sh prev_click_item'.split(): f[nm]=eval(nm)
f.drop(columns=['event_id','user_id','itemID']).to_parquet('feat.parquet')
f[['u','user_id']].drop_duplicates().to_parquet('umap.parquet');f[['i','itemID']].drop_duplicates().to_parquet('imap.parquet')
