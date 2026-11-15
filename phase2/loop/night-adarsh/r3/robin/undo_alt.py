# Lane-A proxy without alt_hits: on lane-A rows (ro_key None) where r2ad offered one of the two hits that the user was
# NOT shown while the other hit WAS shown (the alt_hits swap pattern), revert to the other hit (assumed lane-A pick).
import sys, json, collections, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/'
HITS = ['itm_80aaf0d0c7b07f6e4f37baa26c3e94ad', 'itm_ec1704e050af0e1a5138d716efb34042']
x = pd.read_csv(H + 'd_r2/x_pred.csv'); cat = pd.read_csv(H + 'd_r2/catalog.csv').set_index('itemID')
shown = collections.defaultdict(set)
for l in open(H + 'd_r2/feedback.jsonl'):
    e = json.loads(l)
    for it in e['displayed_items']:
        if it in HITS: shown[e['user_id']].add(it)
for name in sys.argv[1:]:
    ro = json.load(open(H + f'out/ro_{name}.json')); p = pd.read_csv(H + f'out/c_{name}.csv').set_index('rowid').itemID.copy(); n = 0
    for k, r, u, t in zip(ro, x.rowid, x.user_id, x.timestamp):
        if k is not None or p[r] not in HITS: continue
        o = HITS[1 - HITS.index(p[r])]
        if p[r] not in shown[u] and o in shown[u] and cat.valid_from[o] <= t < cat.valid_to[o]:
            p[r] = o; n += 1
    p.to_frame().to_csv(H + f'out/n_{name}.csv'); print(name, 'reverted', n)
