# no-history rows: exact test of "most-clicked item of the last round among items valid at row time" on round 2 (ranking from round-1 events only)
import pandas as pd, numpy as np, pickle
from m1 import boot
D=pickle.load(open('base.pkl','rb')); d=D[2]; cat=d['cat']; CV=dict(zip(cat.itemID,zip(cat.valid_from,cat.valid_to)))
E2=pd.read_parquet('entc2.parquet'); E1=pd.read_parquet('entc1.parquet')
R1=1736380800
# rankings from round-2 input feedback (= what we had at round-2 start)
gc=pd.Series({}); import collections
ck=collections.Counter(); sh=collections.Counter(); newwin=collections.Counter(); newpres=collections.Counter(); seen=set(); nnew=0
FB=sorted(d['FB'],key=lambda e:e['timestamp'])
first={}
for e in FB: first.setdefault(e['user_id'],e['timestamp'])
clicked_before=collections.defaultdict(set)
for e in FB:
    if e['timestamp']<R1:
        if e['clicked_item']: clicked_before[e['user_id']].add(e['clicked_item'])
        continue
    for it in e['displayed_items']: sh[it]+=1
    ci=e['clicked_item']
    if ci: ck[ci]+=1
    if first[e['user_id']]>=R1 and ci:   # user new in round 1, clicked slate
        nnew+=1
        for it in e['displayed_items']: newpres[it]+=1
        newwin[ci]+=1
rank_clicks=[i for i,_ in ck.most_common(40)]
rank_new=[i for i,_ in sorted(newwin.items(),key=lambda kv:-kv[1])][:40]
rank_newrate=sorted([i for i in newpres if newpres[i]>=0.3*nnew],key=lambda i:-newwin[i]/newpres[i])
print('r1 new-user clicked slates',nnew,'| top by clicks',[i[-6:] for i in rank_clicks[:5]],'| by new-user wins',[i[-6:] for i in rank_new[:5]],'| by new-user win rate (pres>=30%)',[i[-6:] for i in rank_newrate[:5]])
X=E2[E2.clk&(E2.ut.isin(['new','cold']))]
rows=X.drop_duplicates('row')[['row','uid','t','ut']].set_index('row')
slate=X.groupby('row').item.agg(set); win=X[X.win==1].set_index('row').item; ours=X[X.ours==1].set_index('row').win
def pick(rank):
    out=[]
    for r,t in zip(rows.index,rows.t):
        it=next((i for i in rank if CV[i][0]<=t<CV[i][1]),None); out.append((it in slate[r], int(it==win[r])))
    return np.array(out)
for nm,rk in [('most-clicked last round, valid now',rank_clicks),('most new-user wins last round',rank_new),('best new-user win rate (pres>=30%)',rank_newrate)]:
    o=pick(rk); rows['on']=o[:,0]; rows['w']=o[:,1]; rows['ours']=ours
    for ut in ['new','cold']:
        x=rows[rows.ut==ut]; se,sed=boot(x,['ours','w'],B=200)
        print(f'{nm:38s} {ut}: n={len(x)} on-slate {x.on.mean():.3f}  LB {100*x.w.mean():.2f} vs ours {100*x.ours.mean():.2f}  diff {100*(x.w.mean()-x.ours.mean()):+.2f} ±{100*sed[1]:.2f}')
tot=E2[E2.clk].row.nunique(); x=rows[rows.ut=='new']; print(f'overall effect of new-user rule: {100*(x.w.sum()-x.ours.sum())/tot:+.2f} pp of all clicked rows ({tot})')
# round-3 candidates from round-2 labels: new-user (no feedback at r2 start) clicked slates
N=E2[E2.clk&(E2.ut=='new')]; nr=N.row.nunique(); g=N.groupby('item').agg(pres=('row','size'),wins=('win','sum'),vt=('vt','first')); g['rate']=g.wins/g.pres; g['pres']=g.pres/nr
allc=E2[E2.clk&(E2.win==1)].item.value_counts()
g['r2_clicks_all_users']=allc.reindex(g.index).fillna(0)
print(g.sort_values('wins',ascending=False).head(6).round(3).assign(tail=lambda x:[i[-6:] for i in x.index]).to_string(index=False))
print('top r2 clicked items overall:',[(i[-6:],int(n)) for i,n in allc.head(5).items()])
