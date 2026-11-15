# compare score_warm picks with solution.py's own _precompute_reoffer + _r3_rules on round-2 input (read-only import)
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'C:/ta/night-shaurya/venue/solution'); sys.path.insert(0, 'C:/ta/night-shaurya/phase2/loop/night-shaurya/r0/analyst')
import solution, score_warm as sw
s = solution._settings(); s.update({"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"})
S = solution.Solver(sw.R2IN, s)
evs, info = solution.read_events([sw.R2IN]); print(info['events'], info['duplicates'])
S._precompute_reoffer(evs)
x = pd.read_csv(sw.R2IN + '/x_pred.csv', dtype={'timestamp': np.int64})
rid = list(S.x['rowout'])
sol = pd.Series(S.ro_key, index=[str(r) for r in rid])
D = sw.data(); r = D['rows']
r = r.assign(sol=sol.reindex(r.rowid.astype(str)).values)
w = r[r.ref.notna()]
print('warm rows', len(w), 'agree', (w.sol == w.ref).mean(), 'sol hit', (w.sol == w.ci).mean()*100, 'mine', (w.ref == w.ci).mean()*100)
nw = r[r.ref.isna()]
print('nonwarm rows with sol pick', nw.sol.notna().sum(), 'hit', (nw.sol == nw.ci).sum())
# total with sol picks where not None else r2ad
oth = pd.read_csv(sw.R2AD, dtype=str).set_index('rowid').itemID
pk = [p if p is not None else oth.get(str(q)) for p, q in zip(r.sol, r.rowid)]
print('total sol+r2ad', np.mean([a == b for a, b in zip(pk, r.ci)])*100)
bad = w[w.sol != w.ref].head(3); print(bad[['user_id','timestamp','ref','sol','ci']].to_string())
pd.to_pickle(r[['rowid','user_id','timestamp','ref','sol','ci']], 'C:/Users/shaur/AppData/Local/Temp/solcheck.pkl')
