# generic candidate-feature builder: history events (dicts) + test rows -> candidate table
import pickle, numpy as np, pandas as pd, collections
def hist_tables(H, t_split):
    """H: list of dict(user_id,timestamp,displayed_items,clicked_item). t_split: start of 'last period' (recent)."""
    rows=[]
    for e in H:
        ci=e['clicked_item']; n=len(e['displayed_items']); rec=int(e['timestamp']>=t_split)
        for it in e['displayed_items']:
            rows.append((e['user_id'],it,e['timestamp'],rec,int(it==ci),int(ci is not None and it!=ci),n))
    L=pd.DataFrame(rows,columns=['uid','item','t','rec','c','lost','n'])
    L['c_r']=L.c*L.rec; L['c_o']=L.c*(1-L.rec); L['s_r']=L.rec; L['s_o']=1-L.rec; L['lost_r']=L.lost*L.rec; L['lost_o']=L.lost*(1-L.rec)
    L['tc']=np.where(L.c==1,L.t,0); L['cw']=L.c*(1-1/L.n)  # click weighted by slate size surprise
    UI=L.groupby(['uid','item']).agg(c_r=('c_r','sum'),c_o=('c_o','sum'),s_r=('s_r','sum'),s_o=('s_o','sum'),lost_r=('lost_r','sum'),lost_o=('lost_o','sum'),
                                     tlc=('tc','max'),tls=('t','max'),cw=('cw','sum')).reset_index()
    UI['c']=UI.c_r+UI.c_o; UI['s']=UI.s_r+UI.s_o
    ev=pd.DataFrame([(e['user_id'],e['timestamp'],int(e['clicked_item'] is not None),int(e['timestamp']>=t_split)) for e in H],columns=['uid','t','ck','rec'])
    Uu=ev.groupby('uid').agg(u_ev=('ck','size'),u_ck=('ck','sum'),u_ev_r=('rec','sum')).reset_index()
    ev['ck_r']=ev.ck*ev.rec; Uu=Uu.merge(ev.groupby('uid').ck_r.sum().rename('u_ck_r').reset_index())
    # last clicked item per user
    lastc=L[L.c==1].sort_values('t').groupby('uid').item.last().rename('lastc').reset_index()
    Uu=Uu.merge(lastc,how='left')
    G=L.groupby('item').agg(g_c=('c','sum'),g_s=('rec','size'),g_c_r=('c_r','sum'),g_s_r=('s_r','sum'),g_u=('uid','nunique')).reset_index()
    return UI,Uu,G
def candidates(UI,Uu,G,cat,T,extra_hits=15):
    """T: DataFrame row,uid,t,items(list),clicked. returns candidate table."""
    T=T.reset_index(drop=True); T['row']=np.arange(len(T))
    S=T[['row','uid','t','items']].explode('items').rename(columns={'items':'item'}); S['on']=1
    Cu=T[['row','uid','t']].merge(UI[['uid','item']],on='uid')
    # global hits: top by recent clicks and by smoothed recent ctr
    g=G.merge(cat,left_on='item',right_on='itemID')
    g['sctr']=(g.g_c_r+1)/(g.g_s_r+10)
    hits=set(g.sort_values('g_c_r',ascending=False).item.head(extra_hits))|set(g.sort_values('sctr',ascending=False).item.head(extra_hits))
    Hc=T[['row','uid','t']].merge(pd.DataFrame({'item':sorted(hits)}),how='cross')
    C=pd.concat([S,Cu,Hc]).groupby(['row','item'],as_index=False).agg(uid=('uid','first'),t=('t','first'),on=('on','max'))
    C['on']=C.on.fillna(0).astype(int)
    C=C.merge(cat.rename(columns={'itemID':'item'}),on='item',how='left')
    C=C[(C.valid_from<=C.t)&(C.t<C.valid_to)]
    C=C.merge(UI,on=['uid','item'],how='left').merge(Uu,on='uid',how='left').merge(G,on='item',how='left')
    for c in ['c_r','c_o','s_r','s_o','lost_r','lost_o','c','s','cw','u_ev','u_ck','u_ev_r','u_ck_r','g_c','g_s','g_c_r','g_s_r','g_u']: C[c]=C[c].fillna(0)
    C['age_c']=np.where(C.tlc>0,(C.t-C.tlc)/86400,99); C['age_s']=np.where(C.tls>0,(C.t-C.tls)/86400,99)
    C['islast']=(C.item==C.lastc).astype(int)
    C['g_ctr']=(C.g_c+1)/(C.g_s+20); C['g_ctr_r']=(C.g_c_r+1)/(C.g_s_r+20)
    C['ui_ctr']=(C.c+0.5)/(C.s+2); C['ui_ctr_r']=(C.c_r+0.5)/(C.s_r+2)
    C['left']=(C.valid_to-C.t)/86400; C['since']=(C.t-C.valid_from)/86400
    # within-row ranks among past clicks
    pc=C[C.c>0].copy()
    pc['crank']=pc.sort_values(['c','tlc'],ascending=False).groupby('row').cumcount()+1
    pc['rrank']=pc.sort_values('tlc',ascending=False).groupby('row').cumcount()+1
    C=C.join(pc[['crank','rrank']]); C[['crank','rrank']]=C[['crank','rrank']].fillna(0)
    C['npc']=C.groupby('row').c.transform(lambda s:(s>0).sum()); C['cmax']=C.groupby('row').c.transform('max'); C['cshare']=C.c/C.u_ck.clip(lower=1)
    C['crel']=C.c/C.cmax.clip(lower=1)
    C=C.merge(T[['row','clicked']],on='row'); C['win']=(C.item==C.clicked).astype(int); C['clk']=C.clicked.notna()
    return C.drop(columns=['lastc','valid_from','valid_to','tlc','tls','clicked'])
FEATS=['c_r','c_o','s_r','s_o','lost_r','lost_o','c','s','cw','u_ev','u_ck','u_ev_r','u_ck_r','g_c','g_s','g_c_r','g_s_r','g_u','age_c','age_s','islast','g_ctr','g_ctr_r','ui_ctr','ui_ctr_r','left','since','crank','rrank','npc','cmax','cshare','crel']
if __name__=='__main__':
    D=pickle.load(open('base.pkl','rb'))
    for r,ts in ((2,1736380800),(1,1736121600+86400)):
        d=D[r]; UI,Uu,G=hist_tables(d['FB'],ts)
        T=d['xp'].rename(columns={'user_id':'uid','timestamp':'t'})[['rowid','uid','t','items','clicked','ours']]
        C=candidates(UI,Uu,G,d['cat'],T)
        T2=T.reset_index(drop=True); T2['row']=np.arange(len(T2))
        C=C.merge(T2[['row','ours']],on='row'); C['ours']=(C.item==C.ours).astype(int)
        C.to_parquet(f'cand{r}.parquet'); print(r,len(C),C.on.sum(),C.groupby('row').size().mean())
