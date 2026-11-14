**Owner: open, pick it up.** Found by the discovery run (bomb-game, fresh-eyes bomb finder 2).

## What
For a warm user, offer **one of the user's own past-clicked items** (the one with the highest smoothed item CTR that is valid at the row's time) instead of the global top-CTR item, whenever `M * ctr(clicked item) > ctr(top item)`, with `M` = the re-click multiplier (start at 2.0–2.5). 80.1 % of x_pred rows have at least one own past-clicked item valid at the row's time (4.9 on average).

The "dead" line "users re-click 0.14 % of the time" is an unconditional rate: round-1 slates almost never re-show an item to the same user (1,688 of 299,095 impressions). **Conditional on being shown again, a past-clicked item is clicked 3 times as often as its item CTR predicts.**

## Evidence (round-1 feedback, 6–8 Jan; "prior" = strictly earlier events of the same user)
| impression type | n | CTR | expected from leave-one-out item CTR |
|---|---|---|---|
| fresh | 297,407 | 0.0834 | 0.0831 |
| shown before, not clicked | 1,511 | 0.0364 ± 0.0048 | 0.0805 |
| shown before, clicked | 177 | 0.2542 ± 0.033 | 0.1082 |

On the score's own metric (which item is chosen, given a click on the slate):
- Clicked slates with exactly one past-clicked item (n = 68): the past-clicked item is the chosen one **0.662 ± 0.055** (user bootstrap) vs 0.391 expected from item CTR and 0.333 chance: **+0.27, 4.9 SE**. Odds multiplier about 3.0 (1-SE range 2.4–3.9).
- Clicked slates with exactly one past-skipped item (n = 228): chosen 0.241 ± 0.028 vs 0.319 expected (−2.8 SE). Multiplier about 0.66.
- Conditional logit with offset on log item CTR: re-click multiplier 3.37, skip multiplier 0.66. It replicates on both halves: days 1–2 b = 1.36 ± 0.34, day 3 b = 1.01 ± 0.40.
- Shuffled-user control (user ids permuted across events): 0.481 on n = 27 for "past-clicked" (SE about 0.10; consistent with the 0.39 item-quality expectation) and 0.331 on n = 284 for "past-skipped" (the skip effect vanishes).
- By hours since the last exposure: 0.75 (n 16, 0–6 h), 0.67 (n 24, 6–24 h), 0.62 (n 21, 24–48 h), 0.57 (n 7, 48–72 h). A downward trend that isn't significant. **x_pred is 1–5 days later, so the multiplier there is the main unknown.**

Pooled-slate simulation (`h1_sim.py`, `h1_sim2.py`): 14 rivals, MNL listener, score = w(ours) / sum of w over the pooled distinct items, 8,000–15,000 x_pred rows, user-bootstrap SE. Listener item weights = all-data smoothed CTR (prior 20). `h1_cal.py` checks that this is calibrated: items ranked top-20 on days 1–2 have a raw day-3 CTR 2.39 ± 0.39 times the mean, against 2.62 predicted.

Gain of "always re-offer the best past click" over "top smoothed-CTR valid item", absolute P(chosen | click):
| rivals | pooled size | M = 1.5 | M = 2.0 | M = 3.0 (measured) |
|---|---|---|---|---|
| CTR clones (6 smoothing variants) | 3.0 | −0.105 | −0.060 | +0.011 ± 0.001 |
| popular (random among top-14 click counts) | 9.4 | −0.022 | +0.004 | **+0.049 ± 0.001** |
| random valid items | 15.0 | −0.019 | +0.016 | **+0.076 ± 0.001** |
| spread over the top-50 CTR items | 13.1 | −0.011 | +0.008 | **+0.043 ± 0.001** |
| half the rivals also re-offer the click | 9.4 | −0.003 | +0.032 | **+0.093 ± 0.001** |

So at the measured multiplier it clears +0.03 under 4 of 5 rival assumptions. It breaks even at M of about 2 on wide slates and about 2.8 if every rival clones the same 3 items. The SEs above are simulation SEs only; the real uncertainty is M (1-SE range 2.4–3.9 at gaps under 72 h) and the rival mix. The thresholded policy (re-offer only when `2.0 * ctr(clicked) > ctr(top)`, 55.5 % of rows switch) gives +0.026 / +0.046 / +0.068 / +0.039 / +0.080 at M = 3 and −0.027 / +0.011 / +0.023 / +0.012 / +0.034 at M = 2.

## How to test
1. Paired held-out check on round-1 feedback, fit on 6–7 Jan and test on clicked slates of 8 Jan: `slate_acc` of (item smoothed CTR) vs (item smoothed CTR × 3.0 if the user clicked the item before, × 0.66 if shown and not clicked). Only about 100 test slates contain a repeat, so also report slate_acc **restricted to slates with a repeat** (pre-registered bar: at least +0.15 at 2 SE or more, user bootstrap), and overall (must not be negative).
2. Control: shuffle user ids across events; the gain must vanish.
3. Count on real x_pred: the share of lane A's offers that are already an own past click. If it is under 30 %, the scorer isn't using this.
4. **After round 1 feedback arrives:** re-measure the multiplier on the pooled slates at 1–5 day gaps (any row where some team offered a user's past click). This decides rounds 2–4. If we want that measurement, some of our round-1 rows must carry a past click; nobody else may offer one.

## Where it goes
`phase2/offer/offer.py`: the candidate set already contains the user's recent clicks; the change is in the final pick (after the LightGBM score): multiply the score of own-past-click candidates by M and of shown-not-clicked candidates by 0.66, or add both as explicit features and check their gain. `venue/solution/solution.py`: nothing but the setting for M. Cold users are unchanged.

## Leak note
All "prior" flags use strictly earlier events of the same user; item CTRs are leave-one-out. The simulation's rival offers are assumptions, not data. No held-out labels are used to choose M in the test above: fix M = 3.0 and 0.66 from 6–7 Jan before looking at 8 Jan.

## Related facts from the same probe
- P(click) falls with the user's event index, not with item age or day: 0.55 on the first event, 0.12 on the 20th. If the score is averaged over realised clicks, the 19.8 % cold rows carry about 36–39 % of the clicks.
- Related: #72 (re-offer the most recent click as a baseline). This issue is about the exposure-conditional evidence and the best past click, not the most recent one.

<details><summary>h1_reclick.py (probe script; outputs in the discovery run's bomb2 folder)</summary>

```python
"""H1: persistent user x item affinity. Within CLICKED slates, how often is a previously-clicked / previously-skipped
item the chosen one, vs the item-CTR expectation? Leak-free: 'prior' = strictly earlier events of the same user;
item weight = leave-one-event-out smoothed CTR."""
import pandas as pd, numpy as np
from scipy.optimize import minimize
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
f=pd.read_parquet(D+'feedback_long.parquet')
f=f.sort_values(['user_id','timestamp','event_id']).reset_index(drop=True)
g=f.groupby(['user_id','itemID'])
f['k']=g.cumcount(); f['pc']=g.clicked.cumsum()-f.clicked
f['lastt']=g.timestamp.shift(); f['gap_h']=(f.timestamp-f.lastt)/3600
it=f.groupby('itemID').clicked.agg(['sum','size']); f=f.join(it,on='itemID')
PR=0.0834; A=20
f['w']=(f['sum']-f.clicked+PR*A)/(f['size']-1+A)       # leave-one-out smoothed CTR
f['rc']=(f.pc>0).astype(int); f['sk']=((f.k>0)&(f.pc==0)).astype(int)
f['anyc']=f.groupby('event_id').clicked.transform('max'); f['n']=f.groupby('event_id').clicked.transform('size')
s=f[(f.anyc==1)&(f.n>=2)].copy()
print('clicked slates',s.event_id.nunique())
for nm in ['rc','sk']:
    e=s[s.groupby('event_id')[nm].transform('sum')==1]
    t=e[e[nm]==1]; e=e.assign(sh=e.w/e.groupby('event_id').w.transform('sum'))
    exp=e[e[nm]==1].sh.mean(); p=t.clicked.mean(); n=len(t)
    # user bootstrap
    us=t.user_id.unique(); rng=np.random.default_rng(0); gb=t.groupby('user_id').clicked.agg(['sum','size']);
    bs=[ (lambda b:(b['sum'].sum()/b['size'].sum()))(gb.sample(len(gb),replace=True,random_state=i)) for i in range(500)]
    print(f'{nm}: clicked slates with exactly one such item n={n}  P(chosen=it)={p:.3f} (user-boot SE {np.std(bs):.3f})  expected from item CTR={exp:.3f}  chance={ (1/e.groupby("event_id").size()).mean():.3f}')
    if nm=='rc':
        print('  by gap since last exposure (h):'); print(t.groupby(pd.cut(t.gap_h,[0,6,24,48,72])).clicked.agg(['mean','size']))
# conditional logit with offset log w : u = log w + b1*rc + b2*sk + b3*log w (calibration)
s['lw']=np.log(s.w); eid=pd.factorize(s.event_id)[0]; ne=eid.max()+1
X=s[['rc','sk','lw']].values.astype(float); y=s.clicked.values
def nll(b,X=X,eid=eid,y=y,ne=ne):
    u=X@b; m=np.zeros(ne); np.maximum.at(m,eid,u) if False else None
    eu=np.exp(u-u.max()); den=np.bincount(eid,eu,ne)
    return -(np.log(eu[y==1])-np.log(den[eid[y==1]])).sum()
r=minimize(nll,np.array([0,0,1.0]),method='BFGS'); b=r.x; se=np.sqrt(np.diag(r.hess_inv))
print('cond. logit  b_reclick=%.3f (se %.3f) mult=%.2f | b_skip=%.3f (se %.3f) mult=%.2f | b_logw=%.3f (se %.3f)'%(b[0],se[0],np.exp(b[0]),b[1],se[1],np.exp(b[1]),b[2],se[2]))
# time-split replication: fit on first 2 days, check on day 3
T0=1736121600
for lo,hi,nm in [(0,2,'days1-2'),(2,3,'day3')]:
    m=((s.timestamp-T0)//86400>=lo)&((s.timestamp-T0)//86400<hi); e2,ne2=pd.factorize(s.event_id[m])[0],s.event_id[m].nunique()
    r2=minimize(nll,np.array([0,0,1.0]),args=(X[m.values],e2,y[m.values],ne2),method='BFGS'); print(nm,'b=',r2.x.round(3),'se=',np.sqrt(np.diag(r2.hess_inv)).round(3), 'n rc imps',int(X[m.values][:,0].sum()))
# shuffled control: permute user ids across events (same timestamps order) -> rc should vanish
rng=np.random.default_rng(1); ev=f[['event_id','user_id']].drop_duplicates('event_id'); ev['u2']=rng.permutation(ev.user_id.values)
h=f.drop(columns=['k','pc']).merge(ev[['event_id','u2']],on='event_id').sort_values(['u2','timestamp','event_id'])
g2=h.groupby(['u2','itemID']); h['k']=g2.cumcount(); h['pc']=g2.clicked.cumsum()-h.clicked
h=h[(h.anyc==1)&(h.n>=2)]; t=h[h.pc>0]; t2=h[(h.k>0)&(h.pc==0)]
print('shuffled-user control: P(chosen | "prior-clicked")=%.3f n=%d ; P(chosen | "prior-skipped")=%.3f n=%d'%(t.clicked.mean(),len(t),t2.clicked.mean(),len(t2)))
# how many x_pred rows can use this
x=pd.read_parquet(D+'x_pred.parquet'); c=pd.read_parquet(D+'catalog.parquet').set_index('itemID')
ck=f[f.clicked==1][['user_id','itemID','w']].drop_duplicates(['user_id','itemID']).join(c,on='itemID',how='inner')
m=x.merge(ck,on='user_id'); m=m[(m.valid_from<=m.timestamp)&(m.timestamp<m.valid_to)]
cov=m.groupby('rowid').agg(nc=('itemID','size'),wmax=('w','max'))
print('x_pred rows with >=1 own past-clicked item valid at row time: %.3f ; mean #valid clicked items %.2f ; mean best-clicked item smoothed CTR %.3f'%(len(cov)/len(x),cov.nc.mean(),cov.wmax.mean()))

```
</details>

- [ ] Held-out slate_acc check with fixed M = 3.0 / 0.66, user bootstrap, shuffled control
- [ ] Share of lane A offers that are own past clicks on round-1 x_pred
- [ ] Add the multiplier (or features) to the lane A pick; run the tests in AGENTS.md section 6
- [ ] Decide the round-1 share of rows that carry a past click (information for rounds 2–4)
- [ ] Re-measure M on round-1 pooled feedback before the round-2 deadline

Claim it in `coord/CLAIMS.md` and comment here before starting.

---
_Generated by [Claude Code](https://claude.ai/code)_
