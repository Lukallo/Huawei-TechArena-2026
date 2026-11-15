# Step 2a: value off-slate picks. (i) q model: retrain Robin r3's official_q LightGBM (same features, folds, params), then
# insert the off-slate pick into the realised slate as an extra item (KEEP: our submitted item stays; SWAP: our submitted item
# leaves, i.e. we were its only offerer), recompute the item and slate-aggregate features, predict with the user's out-of-fold
# model, renormalise over the new slate. (ii) simple: the item's click share on clicked round-2 slates of the same size
# (shrunk to the size mean, prior 10 appearances). Writes C:/ta/scratch/robin/ins.pkl
import pandas as pd, numpy as np, hashlib, lightgbm as lgb, bisect, collections
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'; S = 'C:/ta/scratch/robin/'
LO, HI = 1736812800, 1737244800
C = pd.read_pickle(S + 'cand.pkl')
PC = ['p_r3', 'p_e36', 'p_r3_alt', 'p_e36_alt', 'p_m0.05', 'p_m0.15', 'p_ratio_a0b6']
need = set()
for k in PC:
    for e, p, s, sub in zip(C.event_id, C[k], C.slate, C.p_r2ad):
        if p is not None and p not in s: need.add((e, p, sub))
print('off-slate (event, item) pairs', len(need), flush=True)
lab = pd.read_csv(H + 'd_r2/labels_r2.csv')
lab = lab.sort_values(["timestamp", "event_id"], kind="stable").reset_index(drop=True)
g = lab.groupby(["user_id", "itemID"])
lab["pshow"] = g.cumcount(); lab["pclk"] = g.clicked.cumsum() - lab.clicked
lab["tclk"] = np.where(lab.clicked == 1, lab.timestamp, np.nan)
lab["lastclk"] = g.tclk.transform(lambda s: s.shift().ffill())
lab["rec_d"] = ((lab.timestamp - lab.lastclk) / 86400).fillna(99)
evu = lab.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].copy()
evu["c"] = evu.event_id.map(lab.groupby("event_id", sort=False).clicked.sum())
evu["u_ev"] = evu.groupby("user_id").cumcount(); evu["u_clk"] = evu.groupby("user_id").c.cumsum() - evu.c
lab = lab.merge(evu[["event_id", "u_ev", "u_clk"]], on="event_id")
pre = lab[lab.timestamp < LO]; pop = pre.groupby("itemID").clicked.agg(["sum", "size"])
lab["i_clk"] = lab.itemID.map(pop["sum"]).fillna(0); lab["i_show"] = lab.itemID.map(pop["size"]).fillna(0)
# per (user, item) history in sorted order, for inserted items
lab['pos'] = np.arange(len(lab))
hist = collections.defaultdict(list)
NE = {x[0] for x in need}
ev_user = lab.drop_duplicates('event_id').set_index('event_id').user_id.to_dict(); NUI = {(ev_user[e], i) for e, i, _ in need}
kk = {u + '|' + i for u, i in NUI}; sel = (lab.user_id + '|' + lab.itemID).isin(kk).values
for u, i, p, t, ck in zip(lab.user_id[sel], lab.itemID[sel], lab.pos[sel], lab.timestamp[sel], lab.clicked[sel]): hist[(u, i)].append((p, t, ck))
evpos = lab.groupby('event_id').pos.min().to_dict()
w = lab[(lab.timestamp >= LO) & (lab.timestamp < HI)].copy()
w["n"] = w.groupby("event_id").itemID.transform("size"); w["evclk"] = w.groupby("event_id").clicked.transform("sum")
w = w.drop(columns=["tclk", "lastclk"])
full = lab[["user_id", "itemID", "clicked", "event_id"]]
ui = full.groupby(["user_id", "itemID"]).clicked.agg(["sum", "size"]).rename(columns={"sum": "tc", "size": "ts"}).reset_index()
UI = {(a, b): (c, d) for a, b, c, d in zip(ui.user_id, ui.itemID, ui.tc, ui.ts)}
w = w.merge(ui, on=["user_id", "itemID"], how="left")
w["fc"] = w.tc - w.pclk - w.clicked; w["fs"] = w.ts - w.pshow - 1; w["ac"] = w.pclk + w.fc; w["as_"] = w.pshow + w.fs
w["arate"] = (w.ac + 0.5) / (w.as_ + 2); w["ctr"] = (w.i_clk + 1) / (w.i_show + 5)
ut = full.drop_duplicates("event_id").groupby("user_id").size(); uc = full.groupby("user_id").clicked.sum()
w["ut"] = w.user_id.map(ut); w["uc"] = w.user_id.map(uc) - w.evclk
XC = ("ac", "arate", "as_", "pclk", "ctr")
def aggx(df):
    gg = df.groupby("event_id")
    for col in XC:
        s = gg[col].transform("sum"); df[f"x_{col}_sum"] = s - df[col]
        df[f"x_{col}_max"] = gg[col].transform("max"); df[f"x_{col}_rk"] = gg[col].rank(ascending=False, method="average")
    return df
w = aggx(w)
F = ["n", "pclk", "pshow", "fc", "fs", "ac", "as_", "arate", "rec_d", "ctr", "ut", "uc", "u_clk", "u_ev"] + [c for c in w.columns if c.startswith("x_")]
fold = w.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 5).values; c = (w.evclk == 1).values
s = np.zeros(len(w)); M = []
for k in range(5):
    tr = c & (fold != k)
    m = lgb.train(dict(objective='binary', learning_rate=0.04, num_leaves=31, lambda_l2=1.0, min_data_in_leaf=40, bagging_fraction=0.8,
                       bagging_freq=1, feature_fraction=0.8, verbose=-1, num_threads=4), lgb.Dataset(w.loc[tr, F], w.loc[tr, 'clicked']), 400)
    s[fold == k] = m.predict(w.loc[fold == k, F]); M.append(m); print('fold', k, flush=True)
w["q"] = s / pd.Series(s).groupby(w.event_id.values).transform("sum").values
wq = pd.read_pickle(H + 'wq2.pkl')
chk = w[['event_id', 'itemID', 'q']].merge(wq[['event_id', 'itemID', 'q']], on=['event_id', 'itemID'])
print('reproduction of wq2 q: corr', np.corrcoef(chk.q_x, chk.q_y)[0, 1].round(5), 'max abs diff', (chk.q_x - chk.q_y).abs().max().round(4), flush=True)
# ---- augmented events
base_cols = ["event_id", "user_id", "timestamp", "itemID", "clicked", "pclk", "pshow", "rec_d", "i_clk", "i_show", "u_ev", "u_clk", "evclk", "tc", "ts", "fc", "fs", "ac", "as_", "arate", "ctr", "ut", "uc"]
WE = {e: d for e, d in w.loc[w.event_id.isin(NE), base_cols].groupby('event_id')}
recs = []
for j, (e, item, sub) in enumerate(sorted(need)):
    ev = WE[e]; u = ev.user_id.iat[0]; t = ev.timestamp.iat[0]; p0 = evpos[e]
    hh = [x for x in hist.get((u, item), []) if x[0] < p0]
    pclk = sum(x[2] for x in hh); pshow = len(hh); lc = [x[1] for x in hh if x[2] == 1]
    tc, ts_ = UI.get((u, item), (0, 0))
    new = dict(event_id=e, user_id=u, timestamp=t, itemID=item, clicked=0, pclk=pclk, pshow=pshow, rec_d=(t - lc[-1]) / 86400 if lc else 99,
               i_clk=pop['sum'].get(item, 0), i_show=pop['size'].get(item, 0), u_ev=ev.u_ev.iat[0], u_clk=ev.u_clk.iat[0], evclk=ev.evclk.iat[0],
               tc=tc, ts=ts_, fc=tc - pclk, fs=ts_ - pshow)
    new['ac'] = new['pclk'] + new['fc']; new['as_'] = new['pshow'] + new['fs']; new['arate'] = (new['ac'] + 0.5) / (new['as_'] + 2)
    new['ctr'] = (new['i_clk'] + 1) / (new['i_show'] + 5); new['ut'] = ev.ut.iat[0]; new['uc'] = ev.uc.iat[0]
    for var in ('keep', 'swap'):
        d = ev if var == 'keep' else ev[ev.itemID != sub]
        d = pd.concat([d, pd.DataFrame([new])], ignore_index=True); d['event_id'] = f'{e}|{item}|{var}'; d['n'] = len(d); d['tgt'] = d.itemID == item
        recs.append(d)
A = aggx(pd.concat(recs, ignore_index=True))
fa = A.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 5).values; sa = np.zeros(len(A))
for k in range(5): sa[fa == k] = M[k].predict(A.loc[fa == k, F])
A['q'] = sa / pd.Series(sa).groupby(A.event_id.values).transform('sum').values
T = A[A.tgt].copy(); T[['e', 'item', 'var']] = T.event_id.str.split('|', expand=True)
I = T.pivot_table(index=['e', 'item'], columns='var', values='q').reset_index().rename(columns={'keep': 'q_keep', 'swap': 'q_swap'})
I['n_real'] = I.e.map(w.groupby('event_id').size())
# ---- simple slate-insertion share: item click share on clicked slates of size n_real+1
cw = w[w.evclk == 1]; sh = cw.groupby(['itemID', 'n']).clicked.agg(['sum', 'size']); base = cw.groupby('n').clicked.mean()
def simple(item, n):
    n = min(n, int(cw.n.max())); b = base.get(n, 1.0 / n)
    sm, sz = sh.loc[(item, n)] if (item, n) in sh.index else (0, 0)
    return (sm + 10 * b) / (sz + 10), sz
r = [simple(i, n + 1) for i, n in zip(I.item, I.n_real)]; I['q_simple'] = [x[0] for x in r]; I['simple_support'] = [x[1] for x in r]
I.to_pickle(S + 'ins.pkl')
print(I.describe().round(3).to_string()); open(S + 'q_ins.done', 'w').write('ok')

