"""Shared loader + metrics for the 'sees' probes. Read-only on data."""
import json, numpy as np
D = '/home/user/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/'
def load():
    ev = [json.loads(l) for l in open(D + 'feedback.jsonl')]
    ev.sort(key=lambda e: e['timestamp'])   # file is already time-sorted; stable
    uid, iid = {}, {}
    E, U, T, I, Y, P = [], [], [], [], [], []
    for k, e in enumerate(ev):
        u = uid.setdefault(e['user_id'], len(uid)); c = e.get('clicked_item')
        for p, it in enumerate(e['displayed_items']):
            E.append(k); U.append(u); T.append(e['timestamp']); I.append(iid.setdefault(it, len(iid)))
            Y.append(int(it == c)); P.append(p)
    a = lambda x: np.asarray(x, dtype=np.int64)
    return dict(e=a(E), u=a(U), t=a(T), i=a(I), y=a(Y), p=a(P), n_ev=len(ev), n_u=len(uid), n_i=len(iid), iid=iid, uid=uid)
def slate_acc_per_event(score, e, y, rng):
    """per clicked event: 1 if clicked item has top score (random tie-break). returns (event ids, hit)"""
    s = score + rng.uniform(0, 1e-9, len(score))
    o = np.lexsort((-s, e)); eo = e[o]; first = np.r_[True, eo[1:] != eo[:-1]]
    return eo[first], y[o][first].astype(float)
def boot_se(val, users, B=500, seed=0):
    """SE of mean(val) with a bootstrap over users (val can be a paired difference)."""
    rng = np.random.default_rng(seed); uu, inv = np.unique(users, return_inverse=True)
    s = np.bincount(inv, weights=val, minlength=len(uu)); n = np.bincount(inv, minlength=len(uu)).astype(float)
    m = []
    for _ in range(B):
        k = rng.integers(0, len(uu), len(uu)); m.append(s[k].sum() / n[k].sum())
    return float(np.std(m))
