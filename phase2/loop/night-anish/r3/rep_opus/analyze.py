import pandas as pd, numpy as np
O='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_opus'
m=pd.read_pickle(f'{O}/m.pkl'); rng=np.random.default_rng(0)
def boot(df,num,den=None,B=1000):
    """ratio sum(num)/sum(den) with user bootstrap; num/den boolean/float series aligned to df"""
    den=pd.Series(1.0,index=df.index) if den is None else den
    g=pd.DataFrame({'u':df.user_id,'n':num.astype(float),'d':den.astype(float)}).groupby('u').sum()
    n,d=g.n.values,g.d.values; U=len(g); est=n.sum()/d.sum(); bs=[]
    for _ in range(B//100):
        idx=rng.integers(0,U,(100,U)); bs+=list(n[idx].sum(1)/d[idx].sum(1))
    return 100*est,100*np.std(bs)
def f(e): return f'{e[0]:.2f}±{e[1]:.2f}'
def sfx(i): return i[-8:] if isinstance(i,str) else str(i)
C=m[m.hasclk]
print('clicked slates',len(C),'of',len(m))
print('1. overall score',f(boot(C,C.win)),' onslate (all rows)',f(boot(m,m.onslate)),' onslate clicked',f(boot(C,C.onslate)))
def table(S,name,k=6):
    print(f'\n== {name}: clicked slates {len(S)}, users {S.user_id.nunique()}, our score {f(boot(S,S.win))}, ours on slate {f(boot(S,S.onslate))}')
    # item-level: share of slates holding item, win rate when on slate, wins/all
    on={};wn={}
    for s,c in zip(S.slate,S.clicked):
        for i in s: on[i]=on.get(i,0)+1
        wn[c]=wn.get(c,0)+1
    top=sorted(on,key=lambda i:-on[i])[:k]
    for i in top: print(f'   item {sfx(i)} on {100*on[i]/len(S):.1f}% of slates, wins {100*wn.get(i,0)/on[i]:.1f}% when on, wins share {100*wn.get(i,0)/len(S):.1f}%')
    oc=S.ours.value_counts().head(4)
    for i,n in oc.items():
        T=S[S.ours==i]; print(f'   our pick {sfx(i)}: {n} slates ({100*n/len(S):.1f}%), wins {f(boot(T,T.win))}')
    return on,wn
cold=C[C.seg=='cold']; on,wn=table(cold,'COLD')
X=[i for i in on if i.endswith('0778e6cd')][0]
print('   0778 on slate',f(boot(cold,cold.slate.apply(lambda s:X in s))),' wins when on',f(boot(cold,cold.clicked==X,cold.slate.apply(lambda s:X in s))))
for suf in ['efb34042','6c3e94ad']:
    T=cold[cold.ours.str.endswith(suf)]; print(f'   ours={suf}: n={len(T)} wins {f(boot(T,T.win))}')
# counterfactual: offer X on every cold row
coldall=m[m.seg=='cold']
print('   we offered X on cold rows:',(coldall.ours==X).mean())
# for each our item A, how often A is on cold slates when we did NOT offer A (=others offer it)
pother={}
for A in coldall.ours.unique():
    T=coldall[(coldall.ours!=A)]; pother[A]=T.slate.apply(lambda s:A in s).mean()
cold=cold.copy(); cold['pother']=cold.ours.map(pother)
cold['Xon']=cold.slate.apply(lambda s:X in s)
print('   est share of cold slates where our item is ours alone (removing it changes slate):',f'{100*(1-cold.pother).mean():.1f}%','; X not on slate:',f'{100*(1-cold.Xon.mean()):.2f}%')
naive=(cold.clicked==X)
print('   CF naive (slate unchanged, X wins where it won):',f(boot(cold,naive)))
# upper: also give X the rows where our item won and was ours alone (weighted by prob alone) -- assume all those clicks move to X
up=naive.astype(float)+ (cold.win & (cold.ours!=X)).astype(float)*(1-cold.pother)
print('   CF upper (our solo wins all move to X):',f(boot(cold,up)))
# proportional: lost click redistributed to remaining items by their win odds ~ X gets share ~ X's win share among non-our clicks
nonour=cold[~cold.win]; qX=(nonour.clicked==X).mean()
mid=naive.astype(float)+(cold.win&(cold.ours!=X)).astype(float)*(1-cold.pother)*qX
print(f'   CF mid (lost clicks to X at its non-ours share {100*qX:.1f}%):',f(boot(cold,mid)),' (lost clicks could also go to no-click; this is a ceiling-ish mid)')
# other segments
table(C[C.seg=='seen_novalid'],'SEEN, NO VALID PAST CLICK')
table(C[(C.seg=='warm')&(~C.ourpast)],'WARM, our pick not a past click')
# select/confirm best cold item
print('\n== cold select (days1-3) / confirm (days4-5), win share over all cold clicked slates')
def ws(S):
    w=S.clicked.value_counts()/len(S); return w
A=cold[cold.day<=3]; Bc=cold[cold.day>=4]
wa=ws(A); print('  top on d1-3:',[(sfx(i),round(100*v,1)) for i,v in wa.head(5).items()])
best=wa.index[0]
for i in dict.fromkeys([best,X]+list(wa.index[1:3])):
    print(f'  {sfx(i)}: d1-3 {f(boot(A,A.clicked==i))}  d4-5 {f(boot(Bc,Bc.clicked==i))}')
print('  top on d4-5:',[(sfx(i),round(100*v,1)) for i,v in ws(Bc).head(5).items()])
for dd in range(1,6):
    S=cold[cold.day==dd]; w=ws(S); print(f'  day{dd} n={len(S)} best {sfx(w.index[0])} {100*w.iloc[0]:.1f}%  0778 {100*w.get(X,0):.1f}%  2nd {sfx(w.index[1])} {100*w.iloc[1]:.1f}%')
# prior-day-best rule: offer item that won most on day d-1
pd_rule=[]
for dd in range(2,6):
    prev=ws(cold[cold.day==dd-1]).index[0]; S=cold[cold.day==dd]
    pd_rule.append((dd,sfx(prev),100*(S.clicked==prev).mean(),100*(S.clicked==X).mean()))
print('  prev-day-best rule (day, item, its share, 0778 share):',[(a,b,round(c,1),round(e,1)) for a,b,c,e in pd_rule])
# claim 3
W=C[(C.seg=='warm')&(C.ours!=C.mode2)]
print(f'\n== 3. warm rows ours!=mode2: clicked slates {len(W)} (all rows {((m.seg=="warm")&(m.ours!=m.mode2)).sum()})')
mon=W.apply(lambda r:r.mode2 in r.slate,axis=1)
print('   mode2 on slate',f(boot(W,mon)),' mode2 wins',f(boot(W,W.clicked==W.mode2)),' ours wins',f(boot(W,W.win)), ' mode2 wins|on',f(boot(W,W.clicked==W.mode2,mon)))
print('   our differing picks that were past clicks:',W.ourpast.sum(),'/',len(W), f'({100*W.ourpast.mean():.1f}%)')
for nm,T in [('past click',W[W.ourpast]),('other item',W[~W.ourpast])]:
    print(f'     {nm}: n={len(T)} ours wins {f(boot(T,T.win))} mode2 wins {f(boot(T,T.clicked==T.mode2))}')
