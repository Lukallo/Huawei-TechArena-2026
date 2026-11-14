# Structural MNL with outside (no-click) option fitted on ALL round rows; then E[P(ours|click,slate)] over all rows.
import pandas as pd, numpy as np, hashlib
from scipy.optimize import minimize
T={1:27.17,2:48.53}
def X(w):
    d={}
    d["b0"]=np.ones(len(w))
    for a,b in ((1,1),(2,2),(3,3),(4,5),(6,9),(10,10**6)): d[f"c{a}"]=((w.pclk>=a)&(w.pclk<=b)).astype(float)
    d["never"]=(w.pshow==0).astype(float); d["lshow"]=np.log1p(w.pshow)
    d["shown_noclk"]=((w.pshow>0)&(w.pclk==0)).astype(float)*np.log1p(w.pshow)
    d["r2"]=np.exp(-w.rec_d/2)*(w.rec_d<90); d["r7"]=np.exp(-w.rec_d/7)*(w.rec_d<90)
    d["lctr"]=np.log((w.i_clk+1)/(w.i_show+5)); d["lpop"]=np.log1p(w.i_clk); d["share"]=w.pclk_share
    d["ucr"]=np.log((w.u_clk+1)/(w.u_ev+2)); d["unew"]=(w.u_ev==0).astype(float); d["luev"]=np.log1p(w.u_ev)
    d["ucr_has"]=d["ucr"]*(w.pclk>0)
    return pd.DataFrame(d)
def fit(Xm,y,eid,ne,l2=1e-3,outside=True):
    ev_y=np.bincount(eid,y,ne); w_ev=np.ones(ne) if outside else ev_y
    def f(wt):
        u=np.clip(Xm@wt,-30,30); e=np.exp(u); den=np.bincount(eid,e,ne)+(1.0 if outside else 0.0)
        p=e/den[eid]; ll=(y*u).sum()-(w_ev*np.log(den)).sum()
        g=Xm.T@(y-p*w_ev[eid])
        return -ll/ne+l2*wt@wt, -g/ne+2*l2*wt
    r=minimize(f,np.zeros(Xm.shape[1]),jac=True,method="L-BFGS-B",options=dict(maxiter=500))
    return r.x
for r in (1,2):
    w=pd.read_pickle(f"w{r}.pkl"); Xd=X(w); mu=Xd.mean(); sd=Xd.std().replace(0,1); Xm=((Xd-mu)/sd).values.copy(); Xm[:,0]=1
    eid=pd.factorize(w.event_id)[0]; ne=eid.max()+1; y=w.clicked.values.astype(float); ours=w.is_ours.values==1
    ev_y=np.bincount(eid,y,ne); users=w.groupby(eid).user_id.first().values
    fold=np.array([int(hashlib.md5(u.encode()).hexdigest(),16)%2 for u in users])
    for name,outside in (("MNL+outside (all rows)",True),("clogit (clicked rows only)",False)):
        q=np.zeros(ne); pc=np.zeros(ne)
        for k in (0,1):   # cross-fit by user half
            tr=(fold[eid]!=k) & (np.ones(len(eid),bool) if outside else ev_y[eid]==1)
            e2=pd.factorize(eid[tr])[0]
            wt=fit(Xm[tr],y[tr],e2,e2.max()+1,outside=outside)
            u=Xm@wt; e=np.exp(u); S=np.bincount(eid,e,ne); qo=np.bincount(eid,e*ours,ne)/S
            q[fold==k]=qo[fold==k]; pc[fold==k]=(S/(1+S))[fold==k]
        c=ev_y==1
        us=pd.Series(q).groupby(users).sum().values; rng=np.random.default_rng(0)
        se=100*np.std([us[rng.integers(0,len(us),len(us))].sum()/ne for _ in range(300)])
        print(f"R{r} {name}: target {T[r]} | E all rows {100*q.mean():.2f} (SE {se:.2f}) | E clicked {100*q[c].mean():.2f} vs realised {100*(y*ours).sum()/c.sum():.2f} | E no-click {100*q[~c].mean():.2f}"+(f" | pred click rate {pc.mean():.3f} vs {c.mean():.3f}" if outside else ""))
        if outside:
            win=np.bincount(eid,y*ours,ne)
            print(f"     IPW with model click prob: sum(win/pc)/N = {100*(win/pc).sum()/ne:.2f} ; Hajek = {100*(win/pc).sum()/(c/pc).sum():.2f}")
            pd.DataFrame({"q":q,"pc":pc,"c":c,"win":win,"user":users}).to_pickle(f"q{r}.pkl")
