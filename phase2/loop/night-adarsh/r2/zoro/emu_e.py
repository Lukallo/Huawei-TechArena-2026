import pandas as pd, numpy as np
H='C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'
rng=np.random.default_rng(0)
for T in (3.0,4.0):
    d=pd.read_pickle(f'{H}rows_T{T}.pkl')
    ok=d.r3.notna()&d.r3t.notna()
    ch=d[ok&(d.r3!=d.r3t)]
    wb=(ch.r3==ch.click).astype(float).values; wm=(ch.r3t==ch.click).astype(float).values
    onb=np.array([i in s for i,s in zip(ch.r3,ch.slate)]); onm=np.array([i in s for i,s in zip(ch.r3t,ch.slate)])
    diff=wb-wm; U=ch.u.values; uu,inv=np.unique(U,return_inverse=True)
    su=np.bincount(inv,diff,len(uu)); nu=np.bincount(inv,None,len(uu))
    bs=[]
    for _ in range(1000):
        k=rng.integers(0,len(uu),len(uu)); bs.append(su[k].sum()/nu[k].sum())
    # all warm rows (fallback for every row) scale
    dall=diff.sum()/len(d)
    print(f'T={T}: rows {len(d)}, br&mode2 both {ok.sum()}, changed {len(ch)} ({len(ch)/len(d)*100:.1f}%), users {len(uu)}; '
          f'on changed rows: LB br {wb.mean()*100:.2f} vs mode2 {wm.mean()*100:.2f}, dLB {diff.mean()*100:+.2f} (SE {np.std(bs)*100:.2f}); '
          f'onslate br {onb.mean()*100:.1f} vs m2 {onm.mean()*100:.1f}; per all rows dLB {dall*100:+.3f} (SE {np.std(bs)*len(ch)/len(d)*100:.3f})')
