#!/usr/bin/env python3
"""R183 F1/F3 feature matrices on the C4 pool rows (box6): F1 = K24 v_Xva 141 + rg score frame 277 + 8 raw row cols;
F3 = F1 + 29 P5-member columns (box3_r170_X_c4). Rows = pool va_rowidx order; rg joined by rowid (NaN fill)."""
import os, json, numpy as np, polars as pl
C='box/work/i2c_r18g'; O='box/work/osp_r10'
T=np.load('data/train.npz'); C4=1737676800
Z=np.load('adx/pool_rg/pool_r6_rg.npz'); va=Z['va_rowidx']
X=np.load(f'{C}/v_Xva.npy',mmap_mode='r'); R=np.load(f'{C}/v_Rva.npy'); pos={int(r):j for j,r in enumerate(R)}
idx=np.array([pos[int(r)] for r in va]); Xv=np.asarray(X[idx]).astype(np.float32)
# rg frame (277) joined by rowid into v_Rva then pool
rid=np.load('box5_rg_train_rowid.npy')
path='/home/dcvetkovic/work/perftest/box6_dl/r84/score_1737676800_val_0.parquet'
df=pl.read_parquet(path); cols=[c for c in df.columns if c not in ('rowid','event','user','clicked')]
assert len(cols)==277, len(cols)
fmap={str(r):k for k,r in enumerate(df['rowid'].to_list())}
F=np.asarray(df.select(cols).to_numpy()).astype(np.float32)
RG=np.full((len(R),277),np.nan,np.float32)
for k,r in enumerate(R):
    j=fmap.get(str(rid[int(r)]));
    if j is not None: RG[k]=F[j]
print('rg coverage', np.isfinite(RG).mean())
RGv=RG[idx]
# 8 raw row cols
o=np.argsort(T['r_ev'],kind='stable'); cand=T['r_item'][o].reshape(-1,10).astype(np.int64); Y=T['r_click'][o].reshape(-1,10).astype(bool)
eu=T['e_user'].astype(np.int64); ets=T['e_ts'].astype(np.int64); hoff=T['h_off']; hitem=T['h_item'].astype(np.int64); hts=T['h_ts'].astype(np.int64)
pre=ets<C4
nev=np.bincount(eu[pre],minlength=54456).astype(np.float64)
hc=np.bincount(eu[pre],weights=Y[pre].any(1),minlength=54456)
clk=np.unique(np.repeat(eu[pre],10)[Y[pre].ravel()]*50000+cand[pre].ravel()[Y[pre].ravel()])
nclk=np.bincount(clk//50000,minlength=54456).astype(np.float64)
rate=(hc+5*hc.sum()/max(nev.sum(),1))/(nev+5)
ev=np.unique(T['r_ev'][va]); ev=np.sort(ev)  # event ids in pool (val events)
# pool rows: map each pool row to its event id
row_ev=T['r_ev'][va]
hlen=np.diff(hoff)[row_ev].astype(np.float32)
# last history ts per event
last=np.full(len(ets),-1,np.int64)
start=hoff[:-1]; length=np.diff(hoff)
hev=np.repeat(np.arange(len(ets)),length); np.maximum.at(last,hev,hts)
hours=np.where(last[row_ev]>=0,(C4-last[row_ev])/3600.0,1e6).astype(np.float32)
tb=T['e_tb'][row_ev].astype(np.float32); dt=T['e_dt'][row_ev].astype(np.float32)
# repeat flag per row
from mg_c4_twin3_common import rep_flags
REP,_=rep_flags(cand,hoff,hitem); rep=REP.any(1)[row_ev].astype(np.float32)
RAW=np.column_stack([np.log1p(nev[eu[row_ev]]), np.log1p(nclk[eu[row_ev]]), rate[eu[row_ev]],
                     np.log1p(hlen), np.log1p(hours), tb, dt, rep]).astype(np.float32)
F1=np.concatenate([Xv,RGv,RAW],1); Xc=np.load('box3_r170_X_c4.npy').astype(np.float32)
F3=np.concatenate([F1,Xc],1)
os.makedirs('box/work/r183',exist_ok=True)
np.save('box/work/r183/U_f1_va.npy',F1); np.save('box/work/r183/U_f3_va.npy',F3)
print('F1',F1.shape,'F3',F3.shape,'finite f3 %.4f'%np.isfinite(F3).mean())
json.dump(dict(f1=int(F1.shape[1]),f3=int(F3.shape[1]),cols_k24=141,cols_rg=277,cols_raw=8,cols_xc=29,rows=int(F1.shape[0])),open('box/work/r183/meta.json','w'))
