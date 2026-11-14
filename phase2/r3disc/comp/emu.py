# round-3 emulation: history = r2 input feedback + r2 events before day T ; test = r2 clicked rows >= T
import pickle, pandas as pd, numpy as np, sys
from feat2 import hist_tables
from m1 import boot
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
D=pickle.load(open('base.pkl','rb')); d=D[2]; W=d['W']; cat=d['cat'].rename(columns={'itemID':'item'})
xp=d['xp']
RULES={'m2':lambda P:P.c*1e6-P.age_c,
 'ctr(1,10)':lambda P:(P.c+1)/(P.s+10),'ctr(0.5,10)':lambda P:(P.c+.5)/(P.s+10),'ctr(2,20)':lambda P:(P.c+2)/(P.s+20),'ctr(1,14)':lambda P:(P.c+1)/(P.s+14),'ctr(1,6)':lambda P:(P.c+1)/(P.s+6),
 'ctr(1,20)':lambda P:(P.c+1)/(P.s+20),'ctr(3,30)':lambda P:(P.c+3)/(P.s+30),
 'c-0.1s':lambda P:P.c-0.1*P.s,'c-0.15s':lambda P:P.c-0.15*P.s,'c-0.2s':lambda P:P.c-0.2*P.s,'c-0.1lost-0.2noclk':lambda P:P.c-0.1*P.lost-0.2*P.noclk}
def run(T, rules=RULES, label=''):
    H=list(d['FB'])
    past=xp[xp.timestamp<T]
    for u,t,it,ck in zip(past.user_id,past.timestamp,past['items'],past.clicked):
        H.append(dict(user_id=u,timestamp=t,displayed_items=it,clicked_item=ck if isinstance(ck,str) else None))
    UI,Uu,G=hist_tables(H,W[0])
    te=xp[(xp.timestamp>=T)&xp.clicked.notna()].rename(columns={'user_id':'uid','timestamp':'t'})[['rowid','uid','t','items','clicked','ours']]
    P=te.merge(UI[UI.c>0],on='uid').merge(cat,on='item')
    P=P[(P.valid_from<=P.t)&(P.t<P.valid_to)].copy()
    P['age_c']=(P.t-P.tlc)/86400; P['lost']=P.lost_r+P.lost_o; P['noclk']=P.s-P.c-P.lost
    P['on']=[int(i in s) for i,s in zip(P.item,P['items'])]; P['win']=(P.item==P.clicked).astype(int)
    out=[]; R0=None
    for nm,f in rules.items():
        P['_s']=f(P)
        R=P.sort_values(['_s','c','age_c'],ascending=[False,False,True]).groupby('rowid').head(1).set_index('rowid')[['uid','item','on','win']]
        R['lb']=R.win*R.on
        if R0 is None: R0=R
        J=R0[['uid','lb','item','on','win']].rename(columns={'lb':'m2','item':'m2it','on':'m2on','win':'m2win'}).join(R[['lb','item','on','win']])
        se,sed=boot(J,['m2','lb'],B=200)
        dif=J.item!=J.m2it; both=dif&(J.on==1)&(J.m2on==1)
        out.append(dict(rule=nm,n=len(J),on=J.on.mean(),on_score=100*J[J.on==1].win.mean(),LB=100*J.lb.mean(),dLB=100*(J.lb.mean()-J.m2.mean()),se=100*sed[1],differ=dif.mean(),
                        n_both_on=int(both.sum()),pick_bothon=100*J[both].win.mean(),m2_bothon=100*J[both].m2win.mean()))
    O=pd.DataFrame(out).set_index('rule'); print(f'--- emulation T=day {(T-W[0])/86400:.0f} {label}: warm clicked test rows {O.n.iloc[0]} of {len(te)}'); print(O.drop(columns='n').round(2).to_string())
    return O
if __name__=='__main__':
    for dd in (2,3,4): run(W[0]+dd*86400)
