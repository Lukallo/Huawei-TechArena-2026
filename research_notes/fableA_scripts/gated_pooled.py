import sys; sys.path.insert(0,"work")
exec(open("work/gated_bl22.py").read().split("arms=[")[0])
y10=y.reshape(-1,10); B10=BL.reshape(-1,10)
for arm in [["box5_r18j40dk16s4","box6_j26k24r18gs4"],list(NL),["box6_j26k24r18gs4"]]:
    XG=XP.copy()
    for m in arm: k,c=gated_col(m); XG[:,k]=rn(c)
    new=BL+(pr(XG@(wP/wP.sum()))+NB-s0); n10=new.reshape(-1,10); r=np.random.default_rng(11); out=[]
    for _ in range(500):
        b=r.integers(0,len(y10),len(y10)); out.append((AUC(y10[b].ravel(),n10[b].ravel())-AUC(y10[b].ravel(),B10[b].ravel()))*1e6)
    out=np.array(out); print(f"{'+'.join(a.split('_')[1] for a in arm):30s} pooled Δ {(AUC(y,new)-AUC(y,BL))*1e6:+.1f} | pooled event-bootstrap P(>0) {np.mean(out>0):.3f}, mean {out.mean():+.1f} sd {out.std():.1f} p10 {np.percentile(out,10):+.1f}",flush=True)
