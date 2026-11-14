**Owner: open, pick it up.** Found by the discovery run (lever finder agent, Adarsh's run).

**What:** wherever we score items by smoothed CTR, weight each impression by `exp(-(t_end - t) / tau)` with **tau = 48 h** (prior n = 20, prior mean = the weighted global CTR):
`dctr = (sum w*clicked + 20*g) / (sum w + 20)`. Item appeal on round 1 drifts over time; a time-decayed CTR tracks it. Cheapest ship: use `dctr` in place of plain CTR in the lane A + CTR blend (the one marsellus is testing), and as the item order for the cold path / `k_pop` candidates.

**Evidence** (round-1 feedback, held-out clicked slates, paired user bootstrap, 400-500 reps):
- Split B (fit 6-7 Jan, test 8 Jan, 4,983 clicked slates), item-only scorer:
  - dctr48 vs smoothed CTR (n=20): **AUC +0.0103 ± 0.0026, slate_acc +0.0118 ± 0.0040** (AUC 0.6696 -> 0.6798).
  - tau grid (all positive): 24 h +0.0146 ± 0.0036 AUC, 36 h +0.0124 ± 0.0031, 72 h +0.0082 ± 0.0021, 96 h +0.0080 ± 0.0019.
  - Control, same weights on permuted impression timestamps: AUC −0.0043..−0.0078 (always ≤ 0; lost sample size only).
- Split A (last 20 % by time, 2,831 slates): tau 48 h AUC +0.0093 ± 0.0037; 72 h +0.0091 ± 0.0030.
- Horizon check, split C (fit day 6 only, test day 8, 1-day gap): tau 48 h AUC +0.0057 ± 0.0018, tau 24 h +0.0089 ± 0.0026; slate_acc +0.0033 ± 0.0028 / +0.0076 ± 0.0039. **The gain shrinks with the horizon** (x_pred is 1-5 days ahead), so expect less than the split-B number on days 3-5.
- Inside a blend with lane A (lane A fitted with `venue_offer.fit_model` on 6-7 Jan, z-scored logits): `laneA + w*z(dctr48)` minus `laneA + w*z(ctr)`: w=1 **AUC +0.0075 ± 0.0018, slate_acc +0.0089 ± 0.0026**; w=0.5 +0.0066 ± 0.0016; w=2 +0.0074 ± 0.0020. Permuted-time control inside the blend: −0.0009..+0.0023 (± 0.0017-0.0019).
- Side numbers (marsellus's lane-A-vs-CTR work, not this issue): on split B lane A alone AUC 0.6484, CTR 0.6696, dctr48 0.6798; `laneA + 2*z(dctr48)` beats plain CTR by +0.0064 ± 0.0025 AUC.
- Caveats: (1) on the catalogue-wide argmax the top item is the same under clicks, CTR and dctr (top-1 dctr item = #1 by clicks; top-5 dctr ⊂ top-60 by clicks), so the gain shows up where rows rank many candidates (lane A blend), not in a single global pick. (2) Held-out CTR of the top-K items (#73 metric) is too noisy to confirm: K=10 dctr48_n50 vs clicks +0.079 ± 0.029 on split B, +0.001 ± 0.022 on split C; K=100 clicks beat every CTR variant by ~0.01 ± 0.005 on split B.
- Dead alongside (no 2-SE gain, don't redo): plain prior strength n=50/100/200 (+0.0002 ± 0.0016 AUC); hour-normalised relative risk (−0.0001 ± 0.0026); clicked-slate win rate (−0.016 ± 0.005) and conditional logit (−0.017..−0.024); trend extrapolation on top of dctr48 (B: +0.0023 ± 0.0018, C: +0.0044 ± 0.0023).

**How to test (pre-registered):** fit on 6-7 Jan, test on 8 Jan clicked slates; the shipped blend with `dctr` (tau 48 h) minus the same blend with plain CTR; paired user bootstrap ≥ 400 reps. PASS iff within-slate AUC gain ≥ +0.005 and ≥ 2 SE AND the permuted-timestamp control is within ±2 SE of 0. Re-run once the round-2 feedback is in (fit through day 8, test the round-2 window), because round-2 slates are teams' offers.

**Where it goes:**
- Blend / scoring: `venue/solution/solution.py`, `Solver.score_rows` (where `p = m.score(hs, cand)`), or `phase2/offer/offer.py` `OfferModel.score_raw`. Build the `dctr` array once per run from the events in `Solver._work` (one `np.bincount` over the feedback rows, well under 1 s) with `t_end` = the latest feedback time.
- As a GBDT feature: `phase2/offer/offer.py` `OfferModel._state` (decayed `imp`/`iclk` arrays) + `_item_stat_feats` (new `item_dctr`) + `FEATURES`. The training pairs need as-of decayed counts, so this is the more expensive route; do the blend first.
- Cold path / `k_pop` order: `Solver._set_popularity` (`recent` count -> decayed CTR). Small expected effect (same top item).

**Leak note:** weights use only impressions with `t < t_end` (fit cut). At the venue, `t_end` = the last feedback timestamp; never the x_pred times. The permuted-time control rules out a gain from the weighting itself.

Probe outputs on the discovery machine: `scratchpad/probes/lever/lever1_strength.out`, `lever1b_decay.out`, `lever2_laneA.out`, `lever3_trend.out`, `coverage.out`.

<details><summary>common.py (helpers)</summary>

```python
import pandas as pd, numpy as np
D='/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
def load(q=0.8):
    f=pd.read_parquet(D+'feedback_long.parquet')
    c=pd.read_csv(D+'catalog.csv')
    items=pd.Index(sorted(set(f.itemID)|set(c.itemID)))
    f['i']=items.get_indexer(f.itemID); f['u']=f.user_id.astype('category').cat.codes
    et=f.groupby('event_id').timestamp.first()
    tcut=np.quantile(et.values,q)
    f['tr']=f.timestamp<tcut
    return f,c,items,tcut
def slates(f):
    """clicked slates as list of (user, items array, clicked index)"""
    g=f[f.groupby('event_id').clicked.transform('sum')>0]
    out=[]
    for eid,d in g.groupby('event_id',sort=False):
        out.append((d.u.iat[0], d.i.values, int(np.argmax(d.clicked.values)), d.timestamp.iat[0]))
    return out
def eval_scores(S, sl, rng, B=200):
    """S: item score vector; sl: held-out clicked slates. slate_acc (random ties) + within-slate AUC, user bootstrap SE.
    returns per-slate arrays too for paired comparisons."""
    acc=np.empty(len(sl)); auc=np.empty(len(sl)); users=np.empty(len(sl),int)
    for k,(u,it,ci,t) in enumerate(sl):
        s=S[it]; m=s.max(); top=np.flatnonzero(s==m)
        acc[k]=(ci in top)/len(top)
        o=np.delete(s,ci)
        auc[k]=np.mean((s[ci]>o)+0.5*(s[ci]==o)) if len(o) else np.nan
        users[k]=u
    return acc,auc,users
def boot_diff(a,b,users,B=500,seed=0):
    """paired user-bootstrap of mean(a-b), nan-aware"""
    rng=np.random.default_rng(seed)
    d=a-b; ok=~np.isnan(d); d=d[ok]; us=users[ok]
    uq,inv=np.unique(us,return_inverse=True)
    sums=np.bincount(inv,weights=d,minlength=len(uq)); cnt=np.bincount(inv,minlength=len(uq))
    bs=[]
    for _ in range(B):
        w=rng.multinomial(len(uq),np.ones(len(uq))/len(uq)) if False else np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq))
        bs.append((w*sums).sum()/(w*cnt).sum())
    return d.mean(), np.std(bs)

```
</details>

<details><summary>lever2_laneA.py (lane A blend, paired check, control)</summary>

```python
"""Lever 2: lane A's own signal on held-out day-8 clicked slates (fit 6-7 Jan), vs smoothed CTR and decayed CTR,
and rank blends lane A + CTR variants. Paired user bootstrap."""
import sys, os, time, numpy as np, pandas as pd, polars as pl
R='/home/user/Huawei-TechArena-2026'
sys.path[:0]=[R+'/phase2/offer', R+'/venue/agents', R+'/toolkit', R]
os.environ.setdefault('N_THREADS','2')
from common import *
import venue_offer as vo
f,c,items,_=load(0.8); n=len(items); rng=np.random.default_rng(0)
D6=1736121600; DAY=86400; FE=D6+2*DAY
tr=f[f.timestamp<FE]; te=f[f.timestamp>=FE]
eid=tr.event_id.astype('category').cat.codes
hist=pl.DataFrame({'event_id':eid.values.astype(np.int64),'user_id':tr.u.values.astype(np.int64),
                   'item_id':tr.i.values.astype(np.int64),'timestamp':tr.timestamp.values.astype(np.int64),
                   'clicked':tr.clicked.values.astype(np.int8)})
t=time.time(); m=vo.fit_model(hist,[],n,max_rounds=3000,device='cpu'); print(f"lane A fit {time.time()-t:.0f}s",flush=True)
sl=slates(te)
# histories: user clicks before FE (what the venue model sees), last 50
ck=tr[tr.clicked==1].sort_values('timestamp')
H={u:list(zip(d.i.values,d.timestamp.values)) for u,d in ck.groupby('u')}
hs=[[(int(i),int(t),1) for i,t in H.get(u,[])[-50:]] for (u,_,_,_) in sl]
K=max(len(s[1]) for s in sl); cand=np.full((len(sl),K),-1,np.int64)
for r,(u,it,_,_) in enumerate(sl): cand[r,:len(it)]=it
P=np.asarray(m.score(hs,cand),float)
def ctr(tau=None,pn=20):
    w=np.ones(len(tr)) if tau is None else np.exp(-(FE-tr.timestamp.values)/(tau*3600))
    imp=np.bincount(tr.i,weights=w,minlength=n); clk=np.bincount(tr.i,weights=w*tr.clicked.values,minlength=n)
    g=clk.sum()/imp.sum(); return (clk+pn*g)/(imp+pn)
def ev_rows(Sc):  # per-slate score matrix -> acc, auc
    acc=np.empty(len(sl)); auc=np.full(len(sl),np.nan); us=np.array([s[0] for s in sl])
    for r,(u,it,ci,_) in enumerate(sl):
        s=Sc[r,:len(it)]; top=np.flatnonzero(s==s.max()); acc[r]=(ci in top)/len(top)
        o=np.delete(s,ci)
        if len(o): auc[r]=np.mean((s[ci]>o)+0.5*(s[ci]==o))
    return acc,auc,us
def mat(S): return np.where(cand>=0,S[np.maximum(cand,0)],-np.inf)
def z(M):  # logit, then global standardisation over valid cells
    M=np.log(np.clip(M,1e-6,1-1e-6)/(1-np.clip(M,1e-6,1-1e-6))); v=np.isfinite(M)&(cand>=0)
    return (M-M[v].mean())/M[v].std()
cold=np.array([len(h)==0 for h in hs]); print(f"held-out clicked slates {len(sl)}, cold {cold.mean():.3f}")
C20=mat(ctr()); D48=mat(ctr(48,20)); D24=mat(ctr(24,20))
ZA=z(np.where(cand>=0,P,0.5)); ZC=z(C20); ZD=z(D48)
cands={'laneA':P,'ctr_n20':C20,'dctr48':D48,'dctr24':D24}
for w in (0.5,1,2): cands[f'laneA+{w}*ctr']=ZA+w*ZC; cands[f'laneA+{w}*dctr48']=ZA+w*ZD
res={k:ev_rows(v) for k,v in cands.items()}
for ref in ('laneA','ctr_n20'):
    a0,u0,us=res[ref]
    print(f"\nvs {ref}: {'scorer':20s} acc     d_acc(SE)        auc     d_auc(SE)")
    for k,(a,u,_) in res.items():
        da,sa=boot_diff(a,a0,us); du,su=boot_diff(u,u0,us)
        print(f"   {k:22s} {a.mean():.4f} {da:+.4f}({sa:.4f})  {np.nanmean(u):.4f} {du:+.4f}({su:.4f})")
# key paired: blend with dctr vs blend with ctr at same weight (isolates decay)
print("\ndecay effect inside blend (dctr48 blend - ctr blend):")
for w in (0.5,1,2):
    a1,u1,us=res[f'laneA+{w}*dctr48']; a0,u0,_=res[f'laneA+{w}*ctr']
    print(f"  w={w}: d_acc {boot_diff(a1,a0,us)} d_auc {boot_diff(u1,u0,us)}")
# warm/cold split for best
for nm in ('laneA','ctr_n20','dctr48'):
    a,u,_=res[nm]; print(f"  {nm:8s} warm acc {a[~cold].mean():.4f} auc {np.nanmean(u[~cold]):.4f} | cold acc {a[cold].mean():.4f} auc {np.nanmean(u[cold]):.4f}")
# control: decayed CTR with permuted impression timestamps inside the blend
for r in range(3):
    ts=rng.permutation(tr.timestamp.values); w_=np.exp(-(FE-ts)/(48*3600))
    imp=np.bincount(tr.i,weights=w_,minlength=n); clk=np.bincount(tr.i,weights=w_*tr.clicked.values,minlength=n)
    g=clk.sum()/imp.sum(); Zp=z(mat((clk+20*g)/(imp+20)))
    a,u,us=ev_rows(ZA+1*Zp); a0,u0,_=res['laneA+1*ctr']
    print(f"  CONTROL permuted-time blend w=1 #{r}: d_acc {boot_diff(a,a0,us)} d_auc {boot_diff(u,u0,us)}")

```
</details>

- [ ] Claim in `coord/CLAIMS.md`
- [ ] Add `dctr` (tau 48 h, n 20) next to the CTR used by the blend; keep plain CTR behind a setting
- [ ] Paired held-out check above, PASS bar pre-registered, control reported
- [ ] `python venue/solution/test_solution.py`, `check_local.py`, wall-time under the 240 s budget
- [ ] Re-check on round-2 feedback before round 3

Claim it in `coord/CLAIMS.md` and comment here before starting.

---
_Generated by [Claude Code](https://claude.ai/code)_
