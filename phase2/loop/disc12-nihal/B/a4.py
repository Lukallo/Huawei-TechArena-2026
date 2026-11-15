# a4: game-aware warm rules vs L1 (most recent click) and vs the team's MD (missdecay m=.1,d=.1 on all events) / MC.
# BAR (written before the run): PASS-bomb if rule beats BOTH L1 and MD by >= +1.0 pt/clicked row on blind r2 labels in
#   (i) LB accounting (off-slate pick = 0), z>=3, both halves > 0, AND (ii) both-on-slate h2h > 0 at z>=2, AND (iii) model-valued diff > 0;
#   shuffled-history control ~0 or negative. Lever: >= +0.3 at z>=2 in (i) with (ii),(iii) non-negative.
import pandas as pd, numpy as np, sys
from a2 import *
catv = cat[['itemID', 'valid_from', 'valid_to']]
mode = sys.argv[1]


def prep(hist, test, shuffle=False, novalid=False):
    f, it, ng = feats(hist)
    # shows after last click (all, game)
    h = hist.merge(f[['user_id', 'itemID', 'lastc']], on=['user_id', 'itemID'])
    h = h[h.timestamp > h.lastc]; h['g'] = (h.timestamp >= G0).astype(int)
    a = h.groupby(['user_id', 'itemID']).agg(aft=('g', 'size'), gaft=('g', 'sum')).reset_index()
    f = f.merge(a, how='left', on=['user_id', 'itemID']); f[['aft', 'gaft']] = f[['aft', 'gaft']].fillna(0)
    if shuffle:
        us = f.user_id.unique(); rng = np.random.default_rng(7); mp = dict(zip(us, rng.permutation(us))); f = f.assign(user_id=f.user_id.map(mp))
    t = clicked_slates(test)
    d = design(t, f, it, ng)
    ev = d.groupby('event_id').agg(user_id=('user_id', 'first'), timestamp=('timestamp', 'first'), n=('itemID', 'size')).reset_index()
    top = list(dict.fromkeys(it.sort_values('lpop', ascending=False).itemID.head(15).tolist() + it.sort_values('gpop', ascending=False).itemID.head(15).tolist()))
    c1 = ev[['event_id', 'user_id', 'timestamp']].merge(f[['user_id', 'itemID']], on='user_id')
    c2 = ev[['event_id', 'user_id', 'timestamp']].merge(pd.DataFrame({'itemID': top}), how='cross')
    c = pd.concat([c1, c2]).drop_duplicates(['event_id', 'itemID'])
    if not novalid:
        c = c.merge(catv, on='itemID'); c = c[(c.valid_from <= c.timestamp) & (c.timestamp < c.valid_to)].drop(columns=['valid_from', 'valid_to'])
    c = design(c, f, it, ng); c[['aft', 'gaft']] = c[['aft', 'gaft']].fillna(0)
    key = d[['event_id', 'itemID', 'clicked']].rename(columns={'clicked': 'won'})
    c = c.merge(key, how='left', on=['event_id', 'itemID']); c['on'] = c.won.notna(); c['won'] = c.won.fillna(0)
    c = c.merge(ev[['event_id', 'n']], on='event_id')
    # valuation model: MNL fit on the TEST slates of half the users, applied to all (valuation only, never used to pick)
    hh = (pd.util.hash_pandas_object(d.user_id, index=False).values % 2).astype(bool)
    wv = fit(d[hh]); d['e'] = np.exp(d[FE].values @ wv); S = d.groupby('event_id').e.sum()
    d['pr'] = d.e / d.event_id.map(S)
    print('valuation-model calibration on the other user half:')
    q = d[~hh]; print(q.groupby(pd.qcut(q.pr, 8, duplicates='drop')).agg(pred=('pr', 'mean'), act=('clicked', 'mean'), n=('pr', 'size')).round(3).T.to_string())
    c['e'] = np.exp(c[FE].values @ wv); c['S'] = c.event_id.map(S); c['padd'] = c.e / (c.S + c.e)
    c['val'] = np.where(c.on, c.won, c.padd)
    return c


def rules(c):
    w = c.clicked_any > 0; mrs = c.lastc.fillna(0) / 1e3; cold = c.gpop * 1e3 + c.lpop - 1e9  # cold = most game clicks (then logging clicks); same for every rule
    cc = c.gc + c.lc; sh = c.shows; gm = c.gshow - c.gc; lm = c.shows - c.gshow - c.lc
    V = {}
    V['L1 most recent'] = np.where(w, mrs, cold)
    V['L1B shipped r3c (burnt skip)'] = np.where(w, mrs + np.where(c.aft > 0, 0, 1e9), cold)

    def md(m, d):
        num = cc - m * (sh - cc); return np.where(w, np.where(num > 0, num / (1 + d * c.aft), num) * 1e7 + mrs, cold - 1e12)
    V['MD m.1 d.1 (team)'] = md(.1, .1); V['MC count (team)'] = md(0, 0); V['MDS m.02 d.1'] = md(.02, .1)
    V['MD m.25 d0 all'] = md(.25, 0); V['MD m.25 d.1 all'] = md(.25, .1)

    def g(a, m, ml, d):
        num = c.gc + a * c.lc - m * gm - ml * lm; return np.where(w, np.where(num > 0, num / (1 + d * c.gaft), num) * 1e7 + mrs, cold - 1e12)
    for a in (0, .25, .5, 1):
        for m in (.1, .25, .35):
            V[f'G a{a} m{m}'] = g(a, m, 0, 0)
    V['G a.5 m.25 d.1'] = g(.5, .25, 0, .1); V['G a.5 m.25 ml.1'] = g(.5, .25, .1, 0); V['G a1 m.25 ml.25'] = g(1, .25, .25, 0)
    num = cc - .1 * (sh - cc); mdsc = np.where(num > 0, num / (1 + .1 * c.aft), num)
    for thr in (0.0, 0.5, 0.8):
        V[f'MD, ->cold if sc<={thr}'] = np.where(w & (mdsc > thr), mdsc * 1e7 + mrs, np.where(w, cold - 1e6 + mdsc, cold))
    return V


def report(c, tag):
    print('\n#####', tag)
    V = rules(c)

    def pol(sc):
        return c.assign(sc=sc).sort_values('sc').drop_duplicates('event_id', keep='last').set_index('event_id')[['itemID', 'on', 'won', 'val', 'user_id', 'clicked_any']]
    P = {k: pol(v) for k, v in V.items()}; idx = P['L1 most recent'].index
    P = {k: p.loc[idx] for k, p in P.items()}; u = P['L1 most recent'].user_id.values
    h = (pd.util.hash_pandas_object(pd.Series(u), index=False).values % 2).astype(bool)
    print('clicked slates', len(idx), 'warm share', round(float(P['L1 most recent'].clicked_any.mean()), 3))
    for ref in ('L1B shipped r3c (burnt skip)', 'MD m.1 d.1 (team)'):
        b = P[ref]
        print(f"\n-- vs {ref}:  rule | on-rate | LB | dLB +-SE (z) [h1,h2] | dMV +-SE (z) | differ | both-on n: ref win -> new win, d +-SE | only-ref n,win | only-new n,win")
        for k, p in P.items():
            if k == ref: continue
            dl = p.won.values - b.won.values; se = boot(dl, u); dm = p.val.values - b.val.values; sem = boot(dm, u)
            df = p.itemID.values != b.itemID.values; bo = df & b.on.values & p.on.values; ob = df & b.on.values & ~p.on.values; on_ = df & ~b.on.values & p.on.values
            hb = dl[bo]; seb = boot(hb, u[bo]) if bo.sum() > 50 else np.nan
            print(f"{k:30s} {p.on.mean():.3f} {p.won.mean():.4f} {dl.mean():+.4f} {se:.4f} ({dl.mean() / (se + 1e-12):+5.1f}) [{dl[h].mean():+.4f},{dl[~h].mean():+.4f}] | {dm.mean():+.4f} {sem:.4f} ({dm.mean() / (sem + 1e-12):+5.1f}) | {df.mean():.3f} | "
                  f"{bo.sum()}: {b.won.values[bo].mean():.3f} -> {p.won.values[bo].mean():.3f}, {hb.mean():+.3f} {seb:.3f} | {ob.sum()} {b.won.values[ob].mean() if ob.sum() else 0:.3f} | {on_.sum()} {p.won.values[on_].mean() if on_.sum() else 0:.3f}")
    return P


if mode == 'blind':
    c = prep(fb, L[L.timestamp >= T2]); c.to_parquet('c4_blind.parquet'); report(c, 'BLIND r2 input -> r2 game labels (14-18 Jan)')
elif mode == 'shuf':
    c = prep(fb, L[L.timestamp >= T2], shuffle=True); report(c, 'SHUFFLED-HISTORY CONTROL on blind')
elif mode == 'within':
    for dd in (2, 3):
        C = G0 + dd * 86400; c = prep(fb[fb.timestamp < C], fb[fb.timestamp >= C], novalid=True); report(c, f'WITHIN input: < 9Jan+{dd}d -> rest of round-1 game')
