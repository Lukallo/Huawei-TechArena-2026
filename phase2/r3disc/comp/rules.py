# exact on-slate scoring of "argmax over valid past clicks" rules on round-2 warm clicked rows
import pandas as pd, numpy as np, itertools, sys
from m1 import half, boot
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
def score_rules(P, rules, verbose=True, B=200):
    """P: valid past-click candidates (clicked rows), cols on, win, crank, uid, row + features. rules: dict name->score Series fn"""
    P=P.copy(); P['h']=P.uid.map(half)
    m2=P[P.crank==1].set_index('row')[['win','item','uid','h']].rename(columns={'win':'m2','item':'m2it'})
    out=[]; picks={}
    for nm,f in rules.items():
        P['_s']=f(P)
        i=P.sort_values(['_s','c','age_c'],ascending=[False,False,True]).groupby('row').head(1)
        R=m2.join(i.set_index('row')[['win','on','item']])
        R['lb']=R.win*R.on; R['dif']=R.item!=R.m2it; picks[nm]=R
        d=R[R.dif]; do=d[d.on==1]
        res=dict(rule=nm,differ=R.dif.mean(),on_share_dif=d.on.mean(),n_on_dif=len(do),pick_on=do.win.mean(),m2_on=do.m2.mean(),
                 LB=100*R.lb.mean(),m2=100*R.m2.mean(),dLB=100*(R.lb.mean()-R.m2.mean()))
        for h in (0,1):
            x=R[R.h==h]; res[f'dLB_h{h}']=100*(x.lb.mean()-x.m2.mean())
            xo=x[x.dif&(x.on==1)]; res[f'gain_on_h{h}']=100*(xo.win.mean()-xo.m2.mean())
        se,sed=boot(R.assign(m2=R.m2,lb=R.lb),['m2','lb'],B=B); res['se_dLB']=100*sed[1]
        out.append(res)
    O=pd.DataFrame(out).set_index('rule')
    if verbose: print(O.round(3).to_string())
    return O,picks
if __name__=='__main__':
    P=pd.read_parquet('past2.parquet'); P=P[P.clk]
    P['noclk']=P.s-P.c-P.lost_r-P.lost_o; P['lost']=P.lost_r+P.lost_o
    rules={'m2':lambda P:-P.crank,'recent':lambda P:-P.rrank}
    for a,b in [(0,0),(0.5,1),(1,2),(0.5,2),(1,4),(2,8),(1,10),(0.2,1),(0.1,0.3),(3,10)]:
        rules[f'ctr({a},{b})']=(lambda a,b:lambda P:(P.c+a)/(P.s+b))(a,b)
    for a,b in [(0,0),(0.5,1),(1,2),(1,4)]:
        rules[f'winrate({a},{b})']=(lambda a,b:lambda P:(P.c+a)/(P.c+P.lost+b))(a,b)
    for w in [0.3,0.6]:
        rules[f'ctr_w0={w}(.5,1)']=(lambda w:lambda P:(P.c+.5)/(P.c+P.lost+w*P.noclk+1))(w)
    rules['c-0.3s']=lambda P:P.c-0.3*P.s; rules['c-0.5s']=lambda P:P.c-0.5*P.s; rules['c-0.2s']=lambda P:P.c-0.2*P.s
    rules['c-lost']=lambda P:P.c-P.lost; rules['c-0.5lost']=lambda P:P.c-0.5*P.lost
    rules['ctr_r1only']=lambda P:(P.c_r+.5)/(P.s_r+1)
    score_rules(P,rules)
