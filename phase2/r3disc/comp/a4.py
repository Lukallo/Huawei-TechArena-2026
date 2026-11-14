import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',100)
C=pd.read_parquet('cand2.parquet')
P=C[C.c>0].copy()   # valid past clicks, all rows (clicked or not)
P['raw_ctr']=P.c/P.s; P['raw_ctr_r']=np.where(P.s_r>0,P.c_r/P.s_r.clip(lower=1),-1)
P['wr']=P.c/(P.c+P.lost).where((P.c+P.lost)>0) if 'lost' in P else P.c/(P.c+P.lost_r+P.lost_o)
def rk(col,asc=False,tie='tlc'):
    return P.sort_values([col,'age_c'],ascending=[asc,True]).groupby('row').cumcount()+1
P['r_cnt']=P.crank; P['r_rec']=P.rrank
P['r_uictr']=rk('raw_ctr'); P['r_uictr_s']=rk('ui_ctr'); P['r_gctr']=rk('g_ctr'); P['r_gctr_r']=rk('g_ctr_r'); P['r_cr']=rk('c_r'); P['r_co']=rk('c_o'); P['r_cw']=rk('cw'); P['r_gc']=rk('g_c'); P['r_wr']=rk('wr')
P['r_old']=rk('age_c',asc=False); P['r_left']=rk('left'); P['r_gs']=rk('g_s')
Q=P[(P.npc>=3)]
print('rows with npc>=3:',Q.row.nunique())
for r in ['r_cnt','r_rec','r_uictr','r_uictr_s','r_wr','r_gctr','r_gctr_r','r_cr','r_co','r_cw','r_gc','r_gs','r_old','r_left']:
    g=Q.groupby(Q[r].clip(upper=4)).agg(on=('on','mean'),on_notours=('on',lambda s:np.nan)); 
    g['on_notours']=Q[Q.ours==0].groupby(Q[r].clip(upper=4)).on.mean()
    w=Q[Q.clk&(Q.on==1)].groupby(Q[r].clip(upper=4)).win.mean()
    print(r,'on-slate rate by rank 1..4+:',g.on_notours.round(3).tolist(),' win|on:',w.round(3).tolist())
P.to_parquet('past2.parquet')
