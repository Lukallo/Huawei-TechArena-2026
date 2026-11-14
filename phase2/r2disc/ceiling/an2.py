import pandas as pd, numpy as np, collections
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
S='C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/'
I='C:/Users/luka/Documents/Huawei/phase-2-round-1-input/'
R0=1736380800
ev=pd.read_pickle(S+'r2policy/ev.pkl')
cat=pd.read_csv(I+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
D=pd.read_pickle('rows.pkl')
# ---------- A. static ceilings
print('== A. static-per-user ceilings (clicked rows; a static pick = one item per user for the whole test window)')
for T in [0.0,2.0,4.0]:
    d=D[(D['T']==T)&D.clicked].sort_values(['user','ts']); 
    hs=d.groupby('user').click.agg(lambda s:s.value_counts().iloc[0]).sum()/len(d)
    # split-half: odd rows choose, even rows evaluate (and vice versa)
    d['k']=d.groupby('user').cumcount()%2; w=0;n=0;ws=0
    for u,g in d.groupby('user'):
        for h in (0,1):
            tr=g[g.k==h].click; te=g[g.k!=h]
            if len(te)==0: continue
            n+=len(te)
            if len(tr): w+=(te.click==tr.value_counts().index[0]).sum()
    ship=np.where(d.nV>0,d.F_won,d.ours_won).mean()
    # agreement: consecutive clicked rows same slate
    d['pslate']=d.groupby('user').slate.shift(); d['pclick']=d.groupby('user').click.shift()
    m=d.slate==d.pslate
    print(f'T={T}: shipped LB {ship*100:.1f} | hindsight best static item {hs*100:.1f} (upward biased) | split-half in-window static {w/n*100:.1f} (n={n}) | consecutive same-slate pairs {m.sum()}: same click {100*(d.click[m]==d.pclick[m]).mean():.1f}, consecutive any-slate same click {100*(d.click==d.pclick)[d.pclick.notna()].mean():.1f}')
# ---------- B. slate composition
print('\n== B. slate composition (who is on the pooled round-1 slates)')
for T in [0.0,4.0]:
    Tt=R0+int(T*86400); cnt=collections.Counter(); tot=0; rr=collections.Counter(); rn=collections.Counter(); fr=collections.Counter(); fn=collections.Counter(); bync=collections.Counter(); byncn=collections.Counter()
    stay=[0,0]; nrows=0
    for u,E in ev.items():
        n=collections.Counter(); last={}; shown=set()
        for ts,sl,c,r1,_,_ in E:
            if ts>=Tt: break
            shown|=set(sl)
            if c: n[c]+=1; last[c]=ts
        prev=None
        for ts,sl,c,r1,rowid,ours in E:
            if ts<Tt or not r1: continue
            nrows+=1; sls=set(sl); V=[it for it in n if vf.get(it,9e18)<=ts<vt.get(it,0)]
            byr=sorted(V,key=lambda it:-last[it]); byf=sorted(V,key=lambda it:(-n[it],-last[it]))
            for k,it in enumerate(byr[:6]): rn[k]+=1; rr[k]+=it in sls
            for k,it in enumerate(byf[:6]): fn[k]+=1; fr[k]+=it in sls
            for it in V: byncn[min(n[it],6)]+=1; bync[min(n[it],6)]+=it in sls
            for it in sls:
                tot+=1
                if it in n: cnt['past click']+=1; cnt['  of which most-recent']+= (byr and it==byr[0]); cnt['  of which most-clicked']+=(byf and it==byf[0])
                elif it in shown: cnt['shown before, never clicked']+=1
                else: cnt['never shown to user']+=1
            if prev is not None:
                for it in prev:
                    if vf.get(it,9e18)<=ts<vt.get(it,0): stay[1]+=1; stay[0]+=it in sls
            prev=sls
    print(f'T={T}: rows {nrows}, slate entries/row {tot/nrows:.2f}; entry shares %:',{k:round(100*v/tot,1) for k,v in cnt.items()})
    print('   P(on slate) of user valid past click by RECENCY rank:',{k:round(100*rr[k]/rn[k],1) for k in sorted(rn)},' n',{k:rn[k] for k in sorted(rn)})
    print('   by FREQ rank:',{k:round(100*fr[k]/fn[k],1) for k in sorted(fn)})
    print('   by click count:',{k:round(100*bync[k]/byncn[k],1) for k in sorted(byncn)})
    print(f'   persistence: item on slate at row k is on slate at user next row (if still valid): {100*stay[0]/stay[1]:.1f}%')
# ---------- C. conditional F / R / F2
print('\n== C. T=4 clicked rows: who wins when several of the user past clicks are on the slate')
d=D[(D['T']==4.0)&D.clicked]
m=(~d.FR_same)&d.F_on&d.R_on
print(f'F!=R both on slate: n={m.sum()} F wins {100*d.F_won[m].mean():.1f} R wins {100*d.R_won[m].mean():.1f}')
m2=d.F_on&d.F2_on
print(f'F & F2 both on slate: n={m2.sum()} F wins {100*d.F_won[m2].mean():.1f} F2 wins {100*d.F2_won[m2].mean():.1f}')
x=d[m2].copy(); x['dn']=(x.topn-x.F2n).clip(upper=4)
print(x.groupby('dn').agg(n=('F_won','size'),F=('F_won','mean'),F2=('F2_won','mean'),R=('R_won','mean')).round(3).to_string())
print('by n_on (F on slate): P(F wins), P(F2 wins|F2 on), P(R wins|R on, R!=F)')
for k in range(1,7):
    a=d[(d.n_on.clip(upper=6)==k)&d.F_on]; b=a[a.F2_on]; c=a[a.R_on&~a.FR_same]
    print(k,len(a),round(100*a.F_won.mean(),1),len(b),round(100*b.F2_won.mean(),1) if len(b) else None,len(c),round(100*c.R_won.mean(),1) if len(c) else None)
# IIA-ish: P(F wins | F on) vs topn, split by whether F2 on
x=d[d.F_on&(d.nV>1)].copy(); x['tn']=x.topn.clip(upper=8)
print(x.groupby(['tn','F2_on']).F_won.agg(['size','mean']).unstack().round(3).to_string())
# ---------- D. non-past winners
print('\n== D. winners that are not a past click (T=4)')
c=d[~d.win_past]; print(len(c),'rows; winner previously shown %.1f; toppop50 %.1f'%(100*c.win_shown.mean(),100*c.win_pop.mean()))
print('distinct winner items',c.click.nunique(),'; top10 share',round(100*c.click.value_counts().head(10).sum()/len(c),1))
age=(c.ts-c.click.map(vf))/86400; print('winner age since valid_from (days) quantiles',age.quantile([.1,.25,.5,.75,.9]).round(2).to_dict())
print('popularity (distinct R1 users with it on slate) quantiles',c.win_popcnt.quantile([.1,.5,.9]).to_dict())
