# unified evaluator (T = round start -> exact realised round 2; T later -> round-3 emulation) with extra per-user MNL (MM) scores
import pickle, pandas as pd, numpy as np, sys
from feat2 import hist_tables
from m1 import boot, half
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
D=pickle.load(open('base.pkl','rb')); d=D[2]; W=d['W']; cat=d['cat'].rename(columns={'itemID':'item'}); xp=d['xp']
def mnl(H, a, b, u0, iters=40, decay=None, tref=None):
    """per-user MNL utilities by MM. prior Gamma(a,b) (prior mean a/b). u0: outside-option utility in every event (None -> only clicked events used)."""
    rows=[]
    for k,e in enumerate(H):
        ci=e['clicked_item']
        if ci is None and u0 is None: continue
        w=1.0 if decay is None else decay**((tref-e['timestamp'])/86400)
        for it in e['displayed_items']: rows.append((k,e['user_id'],it,int(it==ci),w))
    L=pd.DataFrame(rows,columns=['ev','uid','item','c','w'])
    key=L.uid+'|'+L.item; L['k'],uniq=pd.factorize(key)
    cw=np.bincount(L.k,L.c*L.w); u=np.full(len(uniq),a/b)
    evc,_=pd.factorize(L.ev)
    for _ in range(iters):
        S=np.bincount(evc,u[L.k])+(u0 or 0.0)
        den=np.bincount(L.k,L.w/S[evc])
        u=(cw+a)/(den+b)
    o=pd.DataFrame({'key':uniq,'u':u}); o[['uid','item']]=o.key.str.split('|',expand=True); return o[['uid','item','u']]
def build(T, mnl_specs={}):
    H=list(d['FB']); past=xp[xp.timestamp<T]
    for u,t,it,ck in zip(past.user_id,past.timestamp,past['items'],past.clicked):
        H.append(dict(user_id=u,timestamp=t,displayed_items=it,clicked_item=ck if isinstance(ck,str) else None))
    UI,Uu,G=hist_tables(H,W[0] if T>W[0] else 1736380800)
    for nm,kw in mnl_specs.items():
        UI=UI.merge(mnl(H,tref=T,**kw).rename(columns={'u':nm}),on=['uid','item'],how='left')
    te=xp[(xp.timestamp>=T)&xp.clicked.notna()].rename(columns={'user_id':'uid','timestamp':'t'})[['rowid','uid','t','items','clicked','ours']]
    P=te.merge(UI[UI.c>0],on='uid').merge(cat,on='item')
    P=P[(P.valid_from<=P.t)&(P.t<P.valid_to)].copy()
    P['age_c']=(P.t-P.tlc)/86400; P['lost']=P.lost_r+P.lost_o; P['noclk']=P.s-P.c-P.lost
    P['on']=[int(i in s) for i,s in zip(P.item,P['items'])]; P['win']=(P.item==P.clicked).astype(int)
    return P,len(te)
def run(P, rules, label='', nte=0):
    out=[]; R0=None; picks={}
    for nm,f in rules.items():
        P['_s']=f(P)
        R=P.sort_values(['_s','c','age_c'],ascending=[False,False,True]).groupby('rowid').head(1).set_index('rowid')[['uid','item','on','win']]
        R['lb']=R.win*R.on; picks[nm]=R
        if R0 is None: R0=R
        J=R0[['uid','lb','item','on','win']].rename(columns={'lb':'m2','item':'m2it','on':'m2on','win':'m2win'}).join(R[['lb','item','on','win']])
        se,sed=boot(J,['m2','lb'],B=150); J['h']=J.uid.map(half)
        dif=J.item!=J.m2it; both=dif&(J.on==1)&(J.m2on==1)
        out.append(dict(rule=nm,on=J.on.mean(),on_score=100*J[J.on==1].win.mean(),LB=100*J.lb.mean(),dLB=100*(J.lb.mean()-J.m2.mean()),se=100*sed[1],
                        dLB_h0=100*(J[J.h==0].lb.mean()-J[J.h==0].m2.mean()),dLB_h1=100*(J[J.h==1].lb.mean()-J[J.h==1].m2.mean()),differ=dif.mean(),
                        n_both_on=int(both.sum()),pick_bothon=100*J[both].win.mean(),m2_bothon=100*J[both].m2win.mean()))
    O=pd.DataFrame(out).set_index('rule'); print(f'--- {label}: warm clicked test rows {P.rowid.nunique()} of {nte}'); print(O.round(2).to_string())
    return O,picks
SPECS={'mA':dict(a=0.5,b=1.0,u0=None),'mB':dict(a=0.2,b=1.0,u0=None),'mC':dict(a=0.5,b=1.0,u0=1.0),'mD':dict(a=0.2,b=1.0,u0=1.0),'mE':dict(a=0.2,b=1.0,u0=3.0),'mF':dict(a=1,b=5.0,u0=1.0),
       'mG':dict(a=0.1,b=1.0,u0=1.0),'mH':dict(a=0.2,b=2.0,u0=0.5)}
RULES={'m2':lambda P:P.c*1e6-P.age_c,'ctr(1,10)':lambda P:(P.c+1)/(P.s+10),'ctr(2,20)':lambda P:(P.c+2)/(P.s+20),'ctr(1,14)':lambda P:(P.c+1)/(P.s+14),'ctr(1,20)':lambda P:(P.c+1)/(P.s+20),'c-0.1s':lambda P:P.c-0.1*P.s,'c-0.15s':lambda P:P.c-0.15*P.s}
for k in SPECS: RULES[k]=(lambda k:lambda P:P[k])(k)
if __name__=='__main__':
    for dd in (0,2,3,4):
        P,n=build(W[0]+dd*86400,SPECS); run(P,RULES,f'T=day {dd}'+(' (REALISED round 2, exact on-slate)' if dd==0 else ' (round-3 emulation)'),n)
