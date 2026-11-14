import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',200)
D=pd.read_pickle('rows.pkl')
def seg(d):
    return np.select([d.nev==0, d.ncl==0, d.nV==0, d.topn>=3, d.topn==2],['5 brand new','4 never clicked','3 past click expired','1 warm top>=3','2a warm top=2'],'2b warm top=1')
D['seg']=seg(D)
# shipped: F if exists else ours
D['ship_on']=np.where(D.nV>0,D.F_on,D.ours_on); D['ship_won']=np.where(D.nV>0,D.F_won,D.ours_won)
def tab(d,by):
    c=d[d.clicked]
    g=c.groupby(by).agg(n=('clicked','size'),on=('ship_on','mean'),LB=('ship_won','mean'),orc_past=('win_past','mean'),bestOn=('bestOn_won','mean'),recent=('R_won','mean'),win_shown=('win_shown','mean'))
    g['share']=g.n/len(c); g['os']=c[c.ship_on].groupby(by).ship_won.mean()
    g['gap_pts_to_pastoracle']=(g.orc_past-g.LB)*g.share*100; g['gap_pts_to_100']=(1-g.LB)*g.share*100
    g['click_rate']=d.groupby(by).clicked.mean()
    return (g[['n','share','click_rate','on','os','LB','recent','bestOn','orc_past','win_shown','gap_pts_to_pastoracle','gap_pts_to_100']]*[1,100,100,100,100,100,100,100,100,100,1,1]).round(1)
for T in [0.0,2.0,4.0]:
    d=D[D['T']==T]; c=d[d.clicked]
    print(f'\n===== T={T} rows {len(d)} clicked {len(c)}  ship: on {c.ship_on.mean()*100:.1f} os {c[c.ship_on].ship_won.mean()*100:.1f} LB {c.ship_won.mean()*100:.1f} | recent LB {np.where(c.nV>0,c.R_won,c.ours_won).mean()*100:.1f} | oracle past-click {c.win_past.mean()*100:.1f} | oracle past-click-or-shown {c.win_shown.mean()*100:.1f} | bestOn(know slate) {c.bestOn_won.mean()*100:.1f}')
    print(tab(d,'seg').to_string())
d=D[D['T']==4.0].copy()
d['sizeb']=d['size'].clip(upper=8); print(tab(d,'sizeb').to_string())
d['gapb']=pd.cut(d.gap,[0,0.25,0.5,1,2,3,5,8,100]).astype(str); print(tab(d,'gapb').to_string())
d['n_on_b']=d.n_on.clip(upper=5); print(tab(d,'n_on_b').to_string())
d['topnb']=d.topn.clip(upper=8); print(tab(d,'topnb').to_string())
d2=D[D['T']==2.0].copy(); d2['dayb']=np.floor(d2.day); print('T=2 by day'); print(tab(d2,'dayb').to_string())
d0=D[D['T']==0.0].copy(); d0['dayb']=np.floor(d0.day); print('T=0 by day'); print(tab(d0,'dayb').to_string())
# winner rank among valid past clicks by freq (T=4)
c=d[d.clicked]; print('winner freq-rank dist (T=4):'); print((c.win_rankf.clip(upper=5).value_counts(normalize=True).sort_index()*100).round(1).to_dict())
print('winner not past: shown-not-clicked %.1f, toppop50 %.1f, neither %.1f'%tuple(100*x for x in [(~c.win_past&c.win_shown).mean(),(~c.win_past&~c.win_shown&c.win_pop).mean(),(~c.win_past&~c.win_shown&~c.win_pop).mean()]))
