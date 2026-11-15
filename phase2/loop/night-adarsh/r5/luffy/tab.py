# Novelty pull tables: per-appearance win rate on clicked slates, by novel x class, user bootstrap SE.
import sys, numpy as np, pandas as pd
RND = int(sys.argv[1]); A = pd.read_pickle(f'C:/ta/scratch/luffy/app_r{RND}.pkl')
A = A[A.hasck == 1].copy()
A['k'] = np.where(A.novel, 'NEW:', 'seen:') + A.ucls
A['lift'] = A.won * A.n          # 1.0 = uniform share of the slate


def tab(S, by, B=200):
    u = pd.factorize(S.user)[0]; nu = u.max() + 1; rng = np.random.default_rng(0)
    out = []
    for key, g in S.groupby(by):
        uu = u[g.index.map(lambda i: True) if False else S.index.get_indexer(g.index)]
        w = np.bincount(uu, g.won, nu); c = np.bincount(uu, minlength=nu).astype(float); l = np.bincount(uu, g.lift, nu)
        bs = []; bl = []
        for _ in range(B):
            s = rng.integers(0, nu, nu); bs.append(w[s].sum() / max(c[s].sum(), 1)); bl.append(l[s].sum() / max(c[s].sum(), 1))
        out.append(dict(zip(by if isinstance(by, list) else [by], key if isinstance(key, tuple) else [key])) |
                   dict(app=len(g), users=g.user.nunique(), win=100 * g.won.mean(), se=100 * np.std(bs), lift=g.lift.mean(), lse=np.std(bl), n=g.n.mean()))
    return pd.DataFrame(out)


pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
S = A.reset_index(drop=True)
segs = {'noclick_game': (S.useg == 'noclick') & (S.born == 'game'), 'noclick_all': S.useg == 'noclick', 'warm_game': (S.useg == 'warm') & (S.born == 'game'), 'warm_all': S.useg == 'warm'}
for nm, m in segs.items():
    T = S[m].reset_index(drop=True)
    if len(T) == 0: continue
    print(f'\n=== round {RND} {nm}: clicked slates {T.event_id.nunique()}, users {T.user.nunique()}')
    print(tab(T, 'k').round(2).to_string(index=False))
    if nm in ('noclick_game', 'noclick_all'):
        print(tab(T, ['day', 'k']).round(2).to_string(index=False))
