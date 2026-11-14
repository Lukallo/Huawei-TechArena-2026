# which deterministic rules over valid past clicks reproduce rival offers? on-slate rate of the rule's pick on ALL warm rows where it differs from P1
import pandas as pd, numpy as np, sys
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
r=int(sys.argv[1]) if len(sys.argv)>1 else 2
C=pd.read_parquet(f'cand{r}.parquet'); P=C[C.c>0].copy(); P['lost']=P.lost_r+P.lost_o
p1=P[P.crank==1].set_index('row').item.rename('p1'); 
rules={'most recent click':lambda P:-P.age_c,'ctr raw c/s':lambda P:P.c/P.s,'ctr(0.5,1)':lambda P:(P.c+.5)/(P.s+1),'ctr(1,2)':lambda P:(P.c+1)/(P.s+2),'ctr(1,4)':lambda P:(P.c+1)/(P.s+4),'ctr(1,10)':lambda P:(P.c+1)/(P.s+10),
 'ctr(1,14)':lambda P:(P.c+1)/(P.s+14),'ctr(1,20)':lambda P:(P.c+1)/(P.s+20),'ctr(1,30)':lambda P:(P.c+1)/(P.s+30),'c-0.05s':lambda P:P.c-.05*P.s,'c-0.1s':lambda P:P.c-.1*P.s,'c-0.2s':lambda P:P.c-.2*P.s,'c-0.5s':lambda P:P.c-.5*P.s,
 'c-lost':lambda P:P.c-P.lost,'c/(c+lost)':lambda P:P.c/(P.c+P.lost),'mode of last-period clicks':lambda P:P.c_r*1e3-P.age_c,'mode of older clicks':lambda P:P.c_o*1e3+P.c_r,'mode, tie oldest':lambda P:P.c*1e3+P.age_c,
 'mode, tie global ctr':lambda P:P.c*1e3+P.g_ctr,'max global clicks':lambda P:P.g_c,'max global ctr':lambda P:P.g_ctr,'max global ctr last period':lambda P:P.g_ctr_r,'least shown':lambda P:-P.s,'min global shows':lambda P:-P.g_s,
 'c*g_ctr':lambda P:P.c*P.g_ctr,'ctr(1,10)*g_ctr':lambda P:(P.c+1)/(P.s+10)*P.g_ctr_r,'slate-surprise cw':lambda P:P.cw}
out=[]
for nm,f in rules.items():
    P['_s']=f(P); R=P.sort_values(['_s','c','age_c'],ascending=[False,False,True]).groupby('row').head(1).set_index('row')[['item','on','ours']].join(p1)
    d=R[(R.item!=R.p1)&(R.ours==0)]
    out.append(dict(rule=nm,differs_from_P1=len(d)/len(R),on_slate_when_differs=d.on.mean(),n=len(d)))
print(f'round {r}: warm rows {len(p1)}'); print(pd.DataFrame(out).set_index('rule').sort_values('on_slate_when_differs',ascending=False).round(3).to_string())
# baseline: a random non-P1 past click on slate
b=P[(P.crank>1)&(P.ours==0)]; print('baseline on-slate rate of a random non-P1 valid past click:',b.on.mean().round(3))
