# Build per-user event lists for the round-2 emulation.
# ev[user] = time-sorted list of (ts, slate tuple, clicked item or None, is_round1, rowid, our_round1_offer)
# Sources: r1in/feedback.jsonl (pre-round history) + round-1 labels cut to the round-1 window, joined to x_pred rowids
# by (user_id, timestamp) and to our round-1 offers by rowid.
import json, collections, pandas as pd
D='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/data/'; OUT='/tmp/claude-0/-home-user-Huawei-TechArena-2026/df415ef6-6351-5860-b11f-f13f5ec17ca9/scratchpad/night-anish/phase2/loop/night-anish/r0/harness/'
cfg=json.load(open(D+'r1in/round_config.json')); W0,W1=cfg['window']
l=pd.read_csv(D+'r1lab/phase-2-round-1-labels.csv.gz')
l=l[(l.timestamp>=W0)&(l.timestamp<W1)]
x=pd.read_parquet(D+'r1in/x_pred.parquet')
ours=pd.read_csv(D+'r1lab/r1_ours_submitted_model_r1sf.csv').set_index('rowid').itemID.to_dict()
evs=[]
for eid,g in l.groupby('event_id',sort=False):
    sl=tuple(g.itemID); c=g.itemID[g.clicked==1].tolist()
    evs.append((g.user_id.iat[0],int(g.timestamp.iat[0]),sl,c[0] if c else None,eid))
xr=collections.defaultdict(list)
for r in x.itertuples(): xr[(r.user_id,int(r.timestamp))].append(r.rowid)
ev=collections.defaultdict(list); used=set(); nfix=0
for u,ts,sl,c,eid in evs:
    cand=[r for r in xr[(u,ts)] if r not in used]
    if len(cand)>1:  # duplicate (user, ts): pair by our offer being on the slate
        nfix+=1; cand=[r for r in cand if ours.get(r) in sl] or cand
    rid=cand[0]; used.add(rid)
    ev[u].append((ts,sl,c,1,rid,ours.get(rid)))
for line in open(D+'r1in/feedback.jsonl'):
    e=json.loads(line); ev[e['user_id']].append((int(e['timestamp']),tuple(e['displayed_items']),e.get('clicked_item') or None,0,None,None))
for u in ev: ev[u].sort(key=lambda z:z[0])
ev=dict(ev); pd.to_pickle(ev,OUT+'ev.pkl')
n1=sum(1 for E in ev.values() for e in E if e[3]); own_on=sum(1 for E in ev.values() for e in E if e[3] and e[5] in e[1])
print('users',len(ev),'r1 events',n1,'rowids used',len(used),'dup fixes',nfix,'r1 clicked',sum(1 for E in ev.values() for e in E if e[3] and e[2]),
      'pre events',sum(1 for E in ev.values() for e in E if not e[3]),'our offer on slate',own_on)
