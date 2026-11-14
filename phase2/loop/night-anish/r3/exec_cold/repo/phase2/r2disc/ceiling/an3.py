import pandas as pd, numpy as np, collections, json
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
D=pd.read_pickle('rows.pkl'); R0=1736380800
D['ship_on']=np.where(D.nV>0,D.F_on,D.ours_on); D['ship_won']=np.where(D.nV>0,D.F_won,D.ours_won)
print('== A. noise ceiling from repeated identical slates (same user, same slate, >=3 clicked rows in window): leave-one-out modal click')
for T in [0.0,2.0,3.0]:
    d=D[(D['T']==T)&D.clicked]; g=d.groupby(['user','slate'])
    sz=g.click.transform('size'); x=d[sz>=3].copy()
    def loo(s):
        vc=s.value_counts(); out=[]
        for c in s:
            v=vc.copy(); v[c]-=1; m=v.max(); tops=v[v==m].index
            out.append((c in tops)/len(tops))
        return pd.Series(out,index=s.index)
    x['loo']=x.groupby(['user','slate']).click.transform(loo)
    # agreement = sum p^2 (unbiased pairs)
    def agr(s):
        vc=s.value_counts().values; n=len(s); return (vc*(vc-1)).sum()/(n*(n-1))
    A=x.groupby(['user','slate']).click.agg(agr); w=x.groupby(['user','slate']).size()
    print(f'T={T}: rows {len(x)} users {x.user.nunique()} | shipped LB on these rows {100*x.ship_won.mean():.1f} | LOO-modal {100*x.loo.mean():.1f} | pair agreement sum p^2 {100*np.average(A,weights=w):.1f} -> max-p between {100*np.average(A,weights=w):.0f} and {100*np.sqrt(np.average(A,weights=w)):.0f} | mean size {x["size"].mean():.2f} n_on {x.n_on.mean():.2f}')
print('\n== B. scenario table T=4: P(F wins | F on slate) by n_on, reweighted to overall topn mix (clicked rows)')
d=D[(D['T']==4.0)&D.clicked&(D.nV>0)].copy(); d['tb']=d.topn.clip(upper=8); d['nb']=d.n_on.clip(upper=5)
wt=d.tb.value_counts(normalize=True)
t=d[d.F_on].groupby(['nb','tb']).F_won.mean().unstack()
print((t*100).round(0).to_string())
print('reweighted P(F wins) by n_on:',{k:round(100*(t.loc[k]*wt).sum()/wt[t.loc[k].notna()].sum(),1) for k in t.index})
# same by number of non-past items on slate
d['npast']=(d['size']-d.n_on).clip(upper=5)
t2=d[d.F_on].groupby(['npast','tb']).F_won.mean().unstack()
print('reweighted P(F wins) by # NON-past items on slate:',{k:round(100*(t2.loc[k]*wt).sum()/wt[t2.loc[k].notna()].sum(),1) for k in t2.index}, d[d.F_on].npast.value_counts().sort_index().to_dict())
# is the click more likely on past vs non-past: 
print('share of clicks going to non-past items by npast:',(100*(1-d.groupby('npast').win_past.mean())).round(1).to_dict())
print('\n== C. emulated-score trend with history length (LB of shipped rule, first test day only)')
for T in [0.0,2.0,3.0,4.0]:
    x=D[(D['T']==T)&D.clicked&(D.day<T+1)]; print(T,len(x),'LB %.1f on %.1f os %.1f oracle-past %.1f'%(100*x.ship_won.mean(),100*x.ship_on.mean(),100*x[x.ship_on].ship_won.mean(),100*x.win_past.mean()))
print('\n== D. projected round-2 clicked-row mix (R2 x_pred rows, history = full R2 feedback) using T=4 per-topn click rates and LB')
I2='C:/Users/luka/Documents/Huawei/phase-2-round-2-input/'
cat=pd.read_csv(I2+'catalog.csv'); vf=dict(zip(cat.itemID,cat.valid_from)); vt=dict(zip(cat.itemID,cat.valid_to))
n=collections.defaultdict(collections.Counter); seen=set()
for l in open(I2+'feedback.jsonl'):
    e=json.loads(l); seen.add(e['user_id'])
    if e['clicked_item']: n[e['user_id']][e['clicked_item']]+=1
xp=pd.read_csv(I2+'x_pred.csv')
def tn(u,ts):
    if u not in seen: return -2
    c=n.get(u)
    if not c: return -1
    v=[k for it,k in c.items() if vf.get(it,9e18)<=ts<vt.get(it,0)]
    return min(max(v),8) if v else 0
xp['tb']=[tn(u,t) for u,t in zip(xp.user_id,xp.timestamp)]
a=D[(D['T']==4.0)].copy(); a['tb']=np.where(a.nV>0,a.topn.clip(upper=8),np.where(a.ncl>0,0,-1))
st=a.groupby('tb').agg(cr=('clicked','mean')); c=a[a.clicked].groupby('tb').agg(LB=('ship_won','mean'),orc=('win_past','mean'),os=('F_won','mean')); st=st.join(c)
z=D[(D['T']==0.0)&(D.nev==0)]; st.loc[-2]=[z.clicked.mean(),z[z.clicked].ours_won.mean(),0,0]
st.loc[0,['LB','orc']]=[st.loc[-1,'LB'],0]
m=xp.tb.value_counts(normalize=True).rename('row_share'); st=st.join(m).fillna(0); st['clk_share']=st.row_share*st.cr/(st.row_share*st.cr).sum()
st['pts']=st.clk_share*st.LB*100; st['gap_to_pastoracle']=st.clk_share*(st.orc-st.LB).clip(lower=0)*100; st['gap_to_100']=st.clk_share*(1-st.LB)*100
print('tb: -2 brand new, -1 never clicked, 0 expired, k = top click count'); print(st.sort_index().round(3).to_string())
print('projected R2 LB %.1f ; past-click oracle %.1f'%(st.pts.sum(),st.pts.sum()+st.gap_to_pastoracle.sum()))
