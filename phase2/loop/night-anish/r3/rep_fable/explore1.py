import pandas as pd, numpy as np
W='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r3/rep_fable'
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data'
m=pd.read_pickle(f'{W}/m.pkl'); fb=pd.read_pickle(f'{W}/fb.pkl'); cat=pd.read_csv(f'{D}/r2in/catalog.csv')
pd.set_option('display.width',250)
def itemtab(g,top=8):
    c=g[g.clicked.notna()]
    ex=g[['rowid','slate']].explode('slate'); on=ex.slate.value_counts()
    exc=c[['rowid','slate']].explode('slate'); onc=exc.slate.value_counts()
    ck=c.clicked.value_counts(); off=g.our.value_counts()
    t=pd.DataFrame({'on_all%':100*on/len(g),'on_clicked%':100*onc/len(c),'click_share%':100*ck/len(c),'we_offer%':100*off/len(g)}).fillna(0)
    t['win_when_on%']=100*ck.reindex(t.index).fillna(0)/onc.reindex(t.index)
    t.index=t.index.str[-8:]
    return t.sort_values('click_share%',ascending=False).head(top).round(1)
for s in ['cold','seen_noclick','warm']:
    print(s); print(itemtab(m[m.seg==s]))
# cold by day for top item
c=m[(m.seg=='cold')&m.clicked.notna()]
top=c.clicked.value_counts().index[:4]
for it in top:
    print(it[-8:], 'by day click share', (c.clicked==it).groupby(c.day).mean().round(3).values, 'on-slate', pd.Series([it in s for s in c.slate],index=c.index).groupby(c.day).mean().round(3).values)
# our cold offers: what items & why not single
g=m[m.seg=='cold']; vc=g.our.value_counts(); print('cold our offers top', [(i[-8:],n) for i,n in vc.head(5).items()], 'n distinct',len(vc))
cat=cat.set_index('itemID')
for it in list(vc.index[:3])+list(top[:3]): print(it[-8:], cat.loc[it].values-1736812800, 'prior clicks',(fb.clicked_item==it).sum(),'prior shows',sum(it in s for s in fb.displayed_items))
# per-user repeat among cold: share of clicks on user's modal clicked item
u=c.groupby('user_id').clicked.agg(lambda x:x.value_counts().iloc[0]/len(x)); print('cold per-user modal share mean',u.mean().round(3),'clicks/user',c.groupby('user_id').size().mean().round(2))
print('cold distinct clicked items',c.clicked.nunique(),'top10 cum share',c.clicked.value_counts(normalize=True).head(10).cumsum().round(3).values)
