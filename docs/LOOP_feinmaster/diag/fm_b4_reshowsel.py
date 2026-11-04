"""fm-bomb-4: does the slate sampler pick WHICH clicked item to re-show by taste or recency?
Events in [C4, C7) (U, V = joint b14 fitted < C4, so re-show impressions are out of sample). Candidate set = distinct
items of the event's own history (all clicked before the event). Compare re-shown vs not re-shown history items on
u.v and recency. Label-free (impressions + histories)."""
import numpy as np
T0=1737331200; D=86400; C4=T0+4*D; C7=T0+7*D
T=dict(np.load('data/train.npz')); U=np.load('data/fm_b2_joint_b14_U.npy'); V=np.load('data/fm_b2_joint_b14_V.npy')
eu=T['e_user']; ets=T['e_ts']; off=T['h_off']; hi=T['h_item']; hts=T['h_ts']; _o=np.argsort(T['r_ev'],kind='stable'); assert (T['r_ev'][_o]==np.repeat(np.arange(len(_o)//10),10)).all(); it=T['r_item'][_o].reshape(-1,10)
ev=np.flatnonzero((ets>=C4)&(ets<C7))
r_uv=[];o_uv=[];r_rank=[];n_c=[];r_cnt=[];o_cnt=[]; pct=[]; pct_uv=[]
for e in ev:
    h=hi[off[e]:off[e+1]]
    if len(h)<2: continue
    sl=set(it[e].tolist())
    # distinct items, recency = position of last occurrence (0 newest)
    items,idx=np.unique(h[::-1],return_index=True)
    cnt=np.array([(h==i).sum() for i in items])
    rs=np.array([i in sl for i in items])
    if not rs.any() or rs.all(): continue
    uv=V[items]@U[eu[e]]
    rec=idx  # 0 = newest
    for j in np.flatnonzero(rs):
        pct.append((rec[j] > rec[~rs]).mean()+0.5*(rec[j]==rec[~rs]).mean())   # >0.5 = older than others
        pct_uv.append((uv[j]>uv[~rs]).mean())
    r_uv.append(uv[rs].mean()); o_uv.append(uv[~rs].mean()); r_cnt.append(cnt[rs].mean()); o_cnt.append(cnt[~rs].mean()); n_c.append(len(items))
pct=np.array(pct); pct_uv=np.array(pct_uv)
print('events with a re-show and >=2 distinct hist items',len(r_uv))
print('u.v re-shown %.4f vs other hist items %.4f'%(np.mean(r_uv),np.mean(o_uv)))
print('P(re-shown u.v > other) %.4f (null 0.5) se %.4f'%(pct_uv.mean(),pct_uv.std()/np.sqrt(len(pct_uv))))
print('recency pct (share of others NEWER than re-shown... >0.5 means re-shown is OLDER) %.4f se %.4f'%(pct.mean(),pct.std()/np.sqrt(len(pct))))
print('click count re-shown %.3f vs other %.3f'%(np.mean(r_cnt),np.mean(o_cnt)))
