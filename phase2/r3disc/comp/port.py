import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
C=pd.read_parquet('cand2.parquet'); C['lost']=C.lost_r+C.lost_o
warmrows=C[C.crank==1].row.unique(); W=C[C.row.isin(warmrows)].copy()
P=W[W.c>0].copy()
def pk(f,nm):
    P['_s']=f(P); i=P.sort_values(['_s','c','age_c'],ascending=[False,False,True]).groupby('row').head(1); return set(zip(i.row,i.item))
S=W[W.on==1]; ent=set(zip(S.row,S.item)); n=len(ent)
hits=S[S.c==0].item.value_counts(); print('warm rows',len(warmrows),'entries',n,'per row',n/len(warmrows))
expl={}
expl['P1 count mode']=pk(lambda P:P.c*1e6-P.age_c,'')
expl['ctr(1,14)']=pk(lambda P:(P.c+1)/(P.s+14),'')
expl['ctr(1,10)']=pk(lambda P:(P.c+1)/(P.s+10),'')
expl['ctr(1,4)']=pk(lambda P:(P.c+1)/(P.s+4),'')
expl['ctr raw']=pk(lambda P:P.c/P.s,'')
expl['most recent']=pk(lambda P:-P.age_c,'')
expl['mode r1 clicks']=pk(lambda P:P.c_r*1e3-P.age_c,'')
expl['max global ctr_r among past']=pk(lambda P:P.g_ctr_r,'')
expl['max global clicks among past']=pk(lambda P:P.g_c,'')
for k,it in enumerate(hits.index[:4]): expl[f'hit {it[-6:]}']=set((r,it) for r in warmrows)
left=set(ent); print('greedy coverage of warm slate entries:')
for nm,s in expl.items():
    hit=len(s&ent); new=len(s&left); left-=s
    print(f'  {nm:32s} rule picks on slate: {hit/len(warmrows):.3f} of rows (precision {hit/len(s):.3f}); newly explained entries {new/n:.3f}; unexplained left {len(left)/n:.3f}')
L=W.merge(pd.DataFrame(list(left),columns=['row','item']),on=['row','item'])
print('unexplained entries by type: past-click',(L.c>0).mean().round(3),'shown-not-clicked',((L.c==0)&(L.s>0)).mean().round(3),'never shown',(L.s==0).mean().round(3))
print(' unexplained past clicks: crank dist',L[L.c>0].crank.clip(upper=6).value_counts(normalize=True).sort_index().round(3).to_dict())
# gate of global hits for warm users
R=W.groupby('row').agg(npc=('npc','first'),cmax=('cmax','first'),u_ck=('u_ck','first'),u_ev=('u_ev','first'),ns=('on','sum'))
top=hits.index[0]; R['h1']=W[(W.item==top)].groupby('row').on.max().reindex(R.index).fillna(0)
p1=P[P.crank==1].set_index('row'); R['p1ctr']=(p1.c/p1.s); R['p1c']=p1.c; R['p1s']=p1.s
print('P(top hit on slate | warm) by P1 count:',R.groupby(R.p1c.clip(upper=8)).h1.mean().round(3).to_dict())
print(' by P1 raw ctr:',R.groupby(pd.cut(R.p1ctr,[0,.1,.2,.3,.5,.99,1])).h1.mean().round(3).to_dict())
print(' by user total clicks:',R.groupby(pd.cut(R.u_ck,[0,1,2,3,5,8,12,100])).h1.mean().round(3).to_dict())
print('slate size by npc:',R.groupby(R.npc.clip(upper=6)).ns.mean().round(2).to_dict(), '| share of size-1 slates by npc',R.groupby(R.npc.clip(upper=6)).ns.apply(lambda s:(s==1).mean()).round(3).to_dict())
