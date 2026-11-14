import sys; sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r1/luffy')
from lib import *
for Td in [1.0, 2.0]:
    R, C, T = load(Td)
    pc = C.groupby('rowid').y.max(); R['inpast'] = R.rowid.map(pc).fillna(0)
    # rank of click among candidates by count, by last
    C['rk_n'] = C.groupby('rowid').n.rank(ascending=False, method='min'); C['rk_l'] = C.groupby('rowid')['last'].rank(ascending=False, method='min')
    ck = C[C.y == 1].set_index('rowid')
    R['click_rk_n'] = R.rowid.map(ck.rk_n); R['click_rk_l'] = R.rowid.map(ck.rk_l)
    from collections import defaultdict
    vf = pd.read_parquet('C:/ta/data/r1in/catalog.parquet', columns=['itemID', 'valid_from']).set_index('itemID').valid_from
    R['click_new'] = R.click.map(vf) >= T
    R['r3win'] = R.r3 == R.click; R['r3on'] = [a in s for a, s in zip(R.r3, R.slate)]
    R['click_is_ours'] = R.click == R.ours
    g = R.groupby('sd')
    print(f'T={Td}')
    print(pd.DataFrame(dict(rows=g.size(), r3LB=g.r3win.mean()*100, r3on=g.r3on.mean()*100, click_in_past=g.inpast.mean()*100,
        click_new_item=g.click_new.mean()*100, click_rkn1=g.click_rk_n.apply(lambda x: (x == 1).mean()*100),
        click_rkl1=g.click_rk_l.apply(lambda x: (x == 1).mean()*100), click_ours=g.click_is_ours.mean()*100,
        slate_len=g.slate.apply(lambda x: x.map(len).mean()))).round(2).to_string())
    # among new-item clicks: how concentrated?
    nc = R[R.click_new]; print('  new-item clicks', len(nc), 'distinct items', nc.click.nunique(), 'top5 share', (nc.click.value_counts().head(5).sum()/max(len(nc),1)*100).round(1))
