# Runtime + switch statistics of rollout.pick on the real round-2 input (no labels). own_prev = our round-1 offers.
import sys, time, json, pandas as pd, numpy as np, rollout, mode4
D = 'C:/Users/luka/Documents/Huawei/phase-2-round-2-input'
j = pd.read_pickle('C:/Users/luka/AppData/Local/Temp/claude/aa3ac8f2a158dced/87e5f0f1-1cd6-4ef3-a3bb-0348b1bbf8d5/scratchpad/labels_r1/joined.pkl')
own = dict(zip(j.event_id, j.ours_sf))
fb = [json.loads(l) for l in open(f'{D}/feedback.jsonl')]
cat = pd.read_csv(f'{D}/catalog.csv'); cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
xp = list(pd.read_csv(f'{D}/x_pred.csv')[['rowid', 'user_id', 'timestamp']].itertuples(index=False, name=None))
N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
sh = mode4.pick(fb, cv, xp, mode='shipped', own_prev=own); m4 = mode4.pick(fb, cv, xp, mode='model', own_prev=own)
for pol, dl in [('greedy', 0.0), ('greedy', 0.10)]:
    t0 = time.time(); out = rollout.pick(fb, cv, xp, own_prev=own, policy_name=pol, delta=dl, N=N, verbose=True)
    k = [r for r in out if r in sh]
    print(pol, dl, 'N', N, 'rows', len(out), 'warm rows', len(k), 'sec %.1f' % (time.time() - t0),
          'differs from mode2 %.1f%% from mode4 %.1f%%' % (100 * np.mean([out[r] != sh[r] for r in k]), 100 * np.mean([out[r] != m4[r] for r in k])),
          'distinct items per user-row sequence: n/a')
