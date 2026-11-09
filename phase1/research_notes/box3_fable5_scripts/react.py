import numpy as np, time
SP='/tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/de1f8bc8-3142-4fee-af89-958d5674c571/scratchpad/'
z=np.load('data/train.npz'); r_ev=z['r_ev']; r_item=z['r_item']; r_click=z['r_click']; e_user=z['e_user']; e_ts=z['e_ts']
E=np.load(SP+'emb14.npz'); V=E['V'][:,1:]
def unit(M): return M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-9)
Vt=unit(V[:,3:11]); Vx=unit(V[:,[0,1,2,11,12]])
C4=1737331200+4*86400
nE=len(e_user); items=r_item.reshape(nE,10); clk=r_click.reshape(nE,10)
hc=clk.sum(1)>0; pos=np.argmax(clk,1)
order=np.lexsort((e_ts,e_user)); u_o=e_user[order]
same_next=np.r_[u_o[1:]==u_o[:-1],False]; same_prev=np.r_[False,u_o[1:]==u_o[:-1]]
nxt=np.full(nE,-1); prv=np.full(nE,-1)
nxt[order[same_next]]=order[np.r_[1:nE]][same_next[:-1]] if False else order[np.where(same_next)[0]+1]
prv[order[same_prev]]=order[np.where(same_prev)[0]-1]
rng=np.random.default_rng(0)
def slate_mean(Vm,ev,excl=None):
    M=Vm[items[ev]]
    if excl is not None:
        M=M.copy(); M[np.arange(len(ev)),excl]=0
    return M.sum(1)
for name,Vm in [('taste8',Vt),('expo5',Vx)]:
    for label,sel in [('clicked',hc),('no-click (random item)',~hc)]:
        m=sel&(nxt>=0)&(prv>=0)&(e_ts>=C4)
        ev=np.where(m)[0]; j=np.where(sel is hc or label=='clicked', pos[ev], rng.integers(0,10,len(ev))) if label=='clicked' else rng.integers(0,10,len(ev))
        vj=Vm[items[ev,j]]
        dn=np.einsum('ek,ek->e',vj,unit(slate_mean(Vm,nxt[ev])))
        dp=np.einsum('ek,ek->e',vj,unit(slate_mean(Vm,prv[ev])))
        ds=np.einsum('ek,ek->e',vj,unit(slate_mean(Vm,ev,j)))
        gap=(e_ts[nxt[ev]]-e_ts[ev])/3600
        d=dn-dp
        print('%s %-22s n=%d  cos(j,next)=%.4f cos(j,prev)=%.4f cos(j,own others)=%.4f  next-prev=%+.4f (SE %.4f)'%(name,label,len(ev),dn.mean(),dp.mean(),ds.mean(),d.mean(),d.std()/np.sqrt(len(d))))
        for lo,hi in [(0,1),(1,6),(6,24),(24,1e9)]:
            g=(gap>=lo)&(gap<hi); print('     gap %3d-%4dh n=%6d next-prev=%+.4f (SE %.4f)'%(lo,min(hi,999),g.sum(),d[g].mean(),d[g].std()/np.sqrt(g.sum())))
# Also: is the NEXT slate's taste-mean closer to the user's taste than the previous? (user-level drift of the sampler)
