import sys; sys.path.insert(0,"work"); from common import *
E=dict(np.load("dl/data/data/eval.npz")); Eh_off=E["h_off"]; Eh_item=E["h_item"]
C4=C0+4*86400; C7=C0+7*86400
def stats(V,cut,ev_rows_items,ev_ts,ev_user,ev_hoff,ev_hitem,ev_hts,label,pre_imp,pre_clk,uev):
    n=len(ev_ts); items=ev_rows_items.reshape(-1,10)
    U=np.zeros((n,V.shape[1])); hl_=np.diff(ev_hoff)
    for k in range(n):
        h=ev_hitem[ev_hoff[k]:ev_hoff[k+1]]
        if len(h): v=V[h].sum(0); U[k]=v/(np.linalg.norm(v)+1e-9)
    Vs=V[items]; cos=np.einsum('ek,eik->ei',U,Vs)
    # repeats
    rep=np.zeros((n,10),bool)
    for k in range(n):
        h=set(ev_hitem[ev_hoff[k]:ev_hoff[k+1]].tolist()); rep[k]=[it in h for it in items[k]]
    G=np.einsum('eik,ejk->eij',Vs,Vs); cdm=(G.sum(2)-1)/9
    pq=np.argsort(np.argsort(pre_imp))/NI  # popularity quantile of items by pre-cut impressions
    ctr=(pre_clk+1)/(pre_imp+20)
    m=hl_>=5
    print(f"{label}: events {n}, h_len mean {hl_.mean():.2f} (==20: {(hl_==20).mean():.3f}, 0: {(hl_==0).mean():.3f}), repeat share {rep.mean():.4f}, slates with repeat {(rep.any(1)).mean():.3f}")
    print(f"   mean cos(u, non-repeat shown) {cos[~rep][np.repeat(m,10).reshape(-1,10)[~rep]].mean():.4f}, max cos per slate {cos[m].max(1).mean():.4f}, sd of cos within slate {cos[m].std(1).mean():.4f}, cdm mean {cdm.mean():.4f} sd {cdm.std():.4f}")
    print(f"   item pop quantile mean {pq[items].mean():.3f} sd {pq[items].std():.3f}, item CTR mean {ctr[items].mean():.4f} sd {ctr[items].std():.4f}, within-slate sd of log pop {np.log1p(pre_imp[items]).std(1).mean():.3f}, user pre-cut events mean {uev.mean():.1f} median {np.median(uev):.0f}, delay median h {np.median((ev_ts-cut)/3600):.1f}")
# EVAL: V<C7 (all train), eval slates
V7=item_vectors(C7); imp7=np.bincount(r_item,minlength=NI).astype(float); clk7=np.bincount(r_item,r_click,minlength=NI).astype(float)
n7=np.bincount(e_user,minlength=NU)
bev=E["r_ev"].reshape(-1,10)[:,0]; hl_e=np.diff(E["h_off"])
stats(V7,C7,E["r_item"],E["e_ts"][bev],E["e_user"][bev],np.r_[0,np.cumsum(hl_e[bev])],np.concatenate([Eh_item[Eh_off[e]:Eh_off[e+1]] for e in bev]),None,"EVAL C7 (block-paired)",imp7,clk7,n7[E["e_user"][bev]])
# D6: first events in [C6,C7)
C6=C0+6*86400; V6=item_vectors(C6); d6rows=np.load("dl/box5_d6_rows.npy"); evs6=r_ev[d6rows].reshape(-1,10)[:,0]
pre6=rts<C6; imp6=np.bincount(r_item[pre6],minlength=NI).astype(float); clk6=np.bincount(r_item[pre6],r_click[pre6],minlength=NI).astype(float); n6=np.bincount(e_user[e_ts<C6],minlength=NU)
stats(V6,C6,r_item[d6rows],e_ts[evs6],e_user[evs6],np.r_[0,np.cumsum(hl[evs6])],np.concatenate([h_item[h_off[e]:h_off[e+1]] for e in evs6]),None,"D6 [C6,C7) first events",imp6,clk6,n6[e_user[evs6]])
