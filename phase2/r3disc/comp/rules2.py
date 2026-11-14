import pandas as pd, numpy as np
from rules import score_rules
P=pd.read_parquet('past2.parquet'); P=P[P.clk]
P['lost']=P.lost_r+P.lost_o; P['noclk']=P.s-P.c-P.lost
rules={}
for a,b in [(1,6),(1,8),(1,10),(1,14),(1,20),(1,30),(2,10),(2,20),(2,30),(3,30),(0.5,10),(0.5,5),(0,10),(0,20),(5,50)]:
    rules[f'ctr({a},{b})']=(lambda a,b:lambda P:(P.c+a)/(P.s+b))(a,b)
for l in [0.05,0.1,0.15,0.2,0.25]:
    rules[f'c-{l}s']=(lambda l:lambda P:P.c-l*P.s)(l)
for l,k in [(0.2,0.1),(0.3,0.1),(0.2,0.0),(0.3,0.0),(0.1,0.2),(0.4,0.1),(0.3,0.2)]:
    rules[f'c-{l}lost-{k}noclk']=(lambda l,k:lambda P:P.c-l*P.lost-k*P.noclk)(l,k)
# split by period: pre-round shows (random slates) vs last round shows
for lr,lo in [(0.2,0.0),(0.2,0.1),(0.2,0.4),(0.15,0.3),(0.25,0.1)]:
    rules[f'c-{lr}s_r-{lo}s_o']=(lambda lr,lo:lambda P:P.c-lr*P.s_r-lo*P.s_o)(lr,lo)
for wr,wo in [(1,0.5),(1,2),(1,1.5),(0.7,1)]:
    rules[f'{wr}c_r+{wo}c_o-0.2s']=(lambda wr,wo:lambda P:wr*P.c_r+wo*P.c_o-0.2*P.s)(wr,wo)
rules['log-odds c*ln(.5/.1)+(s-c)ln(.5/.9)']=lambda P:P.c*np.log(5)+(P.s-P.c)*np.log(.5/.9)
O,_=score_rules(P,rules)
