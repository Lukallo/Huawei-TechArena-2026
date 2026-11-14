import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
P=pd.read_parquet('past2.parquet')
Q=P[(P.npc==2)]
a=Q[Q.crank==1].set_index('row'); b=Q[Q.crank==2].set_index('row')
X=b.join(a[['c','s','c_r','c_o','s_r','s_o','age_c','g_ctr','g_ctr_r','g_c','raw_ctr','ui_ctr','win','lost_r','lost_o','ours']].add_prefix('a_'))
X=X[X.a_ours==1]  # we offered P1, so P2 presence is rival-driven
print('npc==2 rows (ours=P1):',len(X),'P2 on:',X.on.mean().round(3))
X['tie']=X.c==X.a_c; X['b_newer']=X.age_c<X.a_age_c; X['b_ctr_hi']=np.sign(X.raw_ctr-X.a_raw_ctr); X['b_g_hi']=X.g_ctr_r>X.a_g_ctr_r
X['b_r1']=X.c_r>0; X['a_r1']=X.a_c_r>0
def t(by):
    g=X.groupby(by).agg(n=('on','size'),on=('on','mean')); 
    c=X[X.clk&(X.on==1)].groupby(by).agg(nc=('win','size'),p2win=('win','mean'),p1win=('a_win','mean'))
    print(g.join(c).round(3))
t(['tie','b_newer']); t(['b_ctr_hi']); t(['b_g_hi']); t(['b_r1','a_r1']); t(['c','a_c']) 
t(['tie','b_newer','b_ctr_hi']); t(['b_ctr_hi','b_g_hi'])
t([pd.cut(X.raw_ctr-X.a_raw_ctr,[-1,-.5,-.2,-.05,-1e-9,1e-9,.05,.2,.5,1])])
t([pd.cut(np.log(X.g_ctr_r/X.a_g_ctr_r),[-9,-1,-.3,0,.3,1,9])])
