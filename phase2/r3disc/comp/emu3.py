# period-weighted ctr family; pooled emulation (T=2,3,4) + realised r2; cache candidate tables
import pandas as pd, numpy as np, os, itertools
import emu2
from m1 import half
W=emu2.W
def get(dd):
    f=f'P_T{dd}.parquet'
    if not os.path.exists(f):
        P,n=emu2.build(W[0]+dd*86400,{}); P.drop(columns=['items']).to_parquet(f)
    return pd.read_parquet(f)
def picks(P,f):
    P['_s']=f(P)
    return P.sort_values(['_s','c','age_c'],ascending=[False,False,True]).groupby('rowid').head(1).set_index('rowid')[['uid','item','on','win']]
def compare(P,rules,base='m2'):
    R0=picks(P,rules[base]); out=[]
    for nm,f in rules.items():
        R=picks(P,f); J=R0.join(R[['item','on','win']],rsuffix='_r'); dif=J.item!=J.item_r; both=dif&(J.on==1)&(J.on_r==1)
        g=J[both].assign(d=lambda x:x.win_r-x.win).groupby('uid').d.sum(); 
        tot=len(J); se=np.sqrt(len(g))*g.std()/tot if len(g)>1 else 0
        out.append(dict(rule=nm,differ=dif.mean(),pick_on=J.on_r.mean(),both_on_share_of_dif=both.sum()/max(dif.sum(),1),pick=100*J[both].win_r.mean(),base=100*J[both].win.mean(),
                        paired_gain_pp=100*g.sum()/tot,se=100*se,LB_gain=100*((J.win_r*J.on_r).mean()-(J.win*J.on).mean())))
    return pd.DataFrame(out).set_index('rule')
if __name__=='__main__':
    pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
    Ps={dd:get(dd) for dd in (0,2,3,4)}
    rules={'m2':lambda P:P.c*1e6-P.age_c}
    for a,b in [(1,10),(1,14),(1,20),(2,20),(3,30)]:
        rules[f'ctr({a},{b})']=(lambda a,b:lambda P:(P.c+a)/(P.s+b))(a,b)
    for a,b,wo,vo in itertools.product([1,2],[10,20],[0.5,1],[0.25,0.5,1,2]):
        if wo==1 and vo==1: continue
        rules[f'({a}+c_r+{wo}c_o)/({b}+s_r+{vo}s_o)']=(lambda a,b,wo,vo:lambda P:(a+P.c_r+wo*P.c_o)/(b+P.s_r+vo*P.s_o))(a,b,wo,vo)
    for dd in (0,2,3,4):
        O=compare(Ps[dd],rules); print(f'--- T=day {dd}  rows {Ps[dd].rowid.nunique()}'); print(O.round(2).to_string())
