# Official-scale model (port of Luka's phase2/r3disc/official feat.py + item.py, round 2 only, paths repointed).
# q[event, item] = P(item chosen | slate, click): LightGBM on clicked round-2 slates, 5-fold by user, features include the
# user's later events (leave-this-event-out), normalised per slate. Official score of a pick = mean over ALL rows of q
# (off-slate pick = 0). Writes wq2.pkl (event_id, itemID, q, clicked, evclk) and evq2.pkl (one row per event).
import pandas as pd, numpy as np, hashlib, lightgbm as lgb
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
LO, HI = 1736812800, 1737244800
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
w = lab[(lab.timestamp >= LO) & (lab.timestamp < HI)].copy()
w["n"] = w.groupby("event_id").itemID.transform("size"); w["evclk"] = w.groupby("event_id").clicked.transform("sum")
w["pclk_share"] = w.pclk / np.maximum(w.u_clk, 1)
xp = pd.read_csv(H + 'd_r2/x_pred.csv').drop_duplicates(["user_id", "timestamp"])
off = pd.read_csv('C:/ta/data/r2ours/r2_ours_submitted_model_r2ad.csv').rename(columns={"itemID": "ours"})
xp = xp.merge(off, on="rowid"); w = w.merge(xp, on=["user_id", "timestamp"], how="left")
w["is_ours"] = (w.itemID == w.ours).astype(int); w["day"] = (w.timestamp - LO) // 86400
w = w.drop(columns=["tclk", "lastclk"])
full = lab[["user_id", "itemID", "clicked", "event_id"]]
ui = full.groupby(["user_id", "itemID"]).clicked.agg(["sum", "size"]).rename(columns={"sum": "tc", "size": "ts"}).reset_index()
w = w.merge(ui, on=["user_id", "itemID"], how="left")
w["fc"] = w.tc - w.pclk - w.clicked; w["fs"] = w.ts - w.pshow - 1; w["ac"] = w.pclk + w.fc; w["as_"] = w.pshow + w.fs
w["arate"] = (w.ac + 0.5) / (w.as_ + 2); w["ctr"] = (w.i_clk + 1) / (w.i_show + 5)
ut = full.drop_duplicates("event_id").groupby("user_id").size(); uc = full.groupby("user_id").clicked.sum()
w["ut"] = w.user_id.map(ut); w["uc"] = w.user_id.map(uc) - w.evclk
gg = w.groupby("event_id")
for col in ("ac", "arate", "as_", "pclk", "ctr"):
    s = gg[col].transform("sum"); w[f"x_{col}_sum"] = s - w[col]
    w[f"x_{col}_max"] = gg[col].transform("max"); w[f"x_{col}_rk"] = gg[col].rank(ascending=False, method="average")
F = ["n", "pclk", "pshow", "fc", "fs", "ac", "as_", "arate", "rec_d", "ctr", "ut", "uc", "u_clk", "u_ev"] + [c for c in w.columns if c.startswith("x_")]
fold = w.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 5).values; c = (w.evclk == 1).values
s = np.zeros(len(w))
for k in range(5):
    tr = c & (fold != k)
    m = lgb.train(dict(objective='binary', learning_rate=0.04, num_leaves=31, lambda_l2=1.0, min_data_in_leaf=40, bagging_fraction=0.8,
                       bagging_freq=1, feature_fraction=0.8, verbose=-1, num_threads=4), lgb.Dataset(w.loc[tr, F], w.loc[tr, 'clicked']), 400)
    s[fold == k] = m.predict(w.loc[fold == k, F]); print('fold', k, flush=True)
w["q"] = s / pd.Series(s).groupby(w.event_id.values).transform("sum").values
ev = w.drop_duplicates("event_id")[["event_id", "user_id", "timestamp", "n", "evclk", "ours", "day"]].copy()
qi = w.set_index(["event_id", "itemID"]).q.to_dict()
ev["q_ours"] = [qi.get(k, 0.0) for k in zip(ev.event_id, ev.ours)]
ev.to_pickle(H + 'evq2.pkl'); w[["event_id", "itemID", "q", "clicked", "evclk"]].to_pickle(H + 'wq2.pkl')
ck = ev.evclk == 1
print(f"R2 official target 48.53: E[q_ours] all rows {100*ev.q_ours.mean():.2f} | clicked {100*ev.q_ours[ck].mean():.2f} | no-click {100*ev.q_ours[~ck].mean():.2f}")
open(H + 'official_q.done', 'w').write('ok')
