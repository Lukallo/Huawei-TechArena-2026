"""E1: Q1 repeatq / Q2 markov / Q3 borda vs missdecay on warm rows.
python e1.py repro            -> missdecay reproduction (round-2) + emulation anchor
python e1.py select           -> all variants + controls, round-2 days 1-3 only
python e1.py confirm          -> everything: round-2 days 1-3 / 4-5 / pooled + emulation T=3, T=4
Writes nothing except stdout (redirect to a log)."""
import sys, collections, hashlib, random, numpy as np, pandas as pd
D = 'C:/ta/data/'
R0, R2, DAY = 1736380800, 1736812800, 86400
MODE = sys.argv[1] if len(sys.argv) > 1 else 'select'
rng_boot = np.random.default_rng(0)


def load_events():
    fl = pd.read_parquet(D + 'r2in/feedback_long.parquet').sort_values(['user_id', 'timestamp', 'event_id'], kind='stable')
    ev = collections.defaultdict(list)   # user -> [(ts, displayed list, clicked or None)]
    cur = None
    for e, u, t, it, c in zip(fl.event_id.values, fl.user_id.values, fl.timestamp.values, fl.itemID.values, fl.clicked.values):
        if e != cur:
            cur = e; rec = [int(t), [], None]; ev[u].append(rec)
        if it not in rec[1]:
            rec[1].append(it)
        if c == 1:
            rec[2] = it
    for u in ev:
        ev[u].sort(key=lambda r: r[0])
    return ev


def catalog(path):
    c = pd.read_parquet(path)
    return dict(zip(c.itemID.values, zip(c.valid_from.values.tolist(), c.valid_to.values.tolist())))


def mk_valid(cat):
    def valid(it, t):
        w = cat.get(it)
        return w is not None and w[0] <= t < w[1]
    return valid


# ------------------------------------------------------------------ per-user frozen state from history
def user_state(E):
    """E: events (sorted) of one user in the history. Returns per-item dict: c, s, since, lastc(event idx),
    plus click sequence."""
    cnt, shw, lastc, since, seq = {}, {}, {}, {}, []
    for j, (tt, ds, cc) in enumerate(E):
        dd = list(ds)
        if cc is not None and cc not in dd:
            dd.append(cc)
        for ci in dd:
            shw[ci] = shw.get(ci, 0) + 1
            if ci in lastc and ci != cc:
                since[ci] = since.get(ci, 0) + 1
        if cc is not None:
            cnt[cc] = cnt.get(cc, 0) + 1; lastc[cc] = j; since[cc] = 0; seq.append(cc)
    return cnt, shw, lastc, since, seq


def md_score(c, s, since, m=0.1, d=0.1):
    num = c - m * (s - c)
    return (num / (1.0 + d * since)) if num > 0 else num


# ------------------------------------------------------------------ fits from history (all users)
def fit(hist):
    """q counts per item (with per-user contributions for leave-user-out), f(k) counts, transitions."""
    qc, qw = collections.Counter(), collections.Counter()
    quc = {}                        # user -> Counter item -> (cand, win)
    fk_n, fk_w = collections.Counter(), collections.Counter()
    T = collections.defaultdict(collections.Counter)
    for u, E in hist.items():
        last_t = {}                 # item -> idx of last click (for recency rank)
        prev = None
        uc = collections.defaultdict(lambda: [0, 0])
        for j, (tt, ds, cc) in enumerate(E):
            if cc is not None and last_t:
                order = sorted(last_t, key=lambda i: -last_t[i])
                rk = {i: min(k + 1, 10) for k, i in enumerate(order)}
                for i in ds:
                    if i in last_t:
                        w = int(i == cc)
                        qc[i] += 1; qw[i] += w; uc[i][0] += 1; uc[i][1] += w
                        fk_n[rk[i]] += 1; fk_w[rk[i]] += w
            if cc is not None:
                if prev is not None:
                    T[prev][cc] += 1
                prev = cc; last_t[cc] = j
        quc[u] = dict(uc)
    q0 = sum(qw.values()) / max(sum(qc.values()), 1)
    return dict(qc=qc, qw=qw, quc=quc, q0=q0, fk_n=fk_n, fk_w=fk_w, T=T)


def make_q(F, strength=5.0, shuffle=False, seed=0):
    qc, qw, quc, q0 = F['qc'], F['qw'], F['quc'], F['q0']
    if not shuffle:
        def q(u, i):
            c, w = qc.get(i, 0), qw.get(i, 0)
            p = quc.get(u, {}).get(i)
            if p:
                c -= p[0]; w -= p[1]
            return (w + strength * q0) / (c + strength)
        return q
    items = sorted(qc)
    perm = items[:]; random.Random(seed).shuffle(perm)
    mp = dict(zip(items, perm))
    def qs(u, i):
        j = mp.get(i)
        if j is None:
            return q0
        return (qw[j] + strength * q0) / (qc[j] + strength)
    return qs


def make_f(F):
    return {k: (F['fk_w'].get(k, 0) + 1) / (F['fk_n'].get(k, 0) + 2) for k in range(1, 11)}


def shuffled_T(T, seed=0):
    src = sorted(T); perm = src[:]; random.Random(seed).shuffle(perm)
    return {a: T[b] for a, b in zip(src, perm)}


# ------------------------------------------------------------------ rules
def rankdesc(vals):
    """average ranks, 1 = largest."""
    a = np.asarray(vals, float)
    from scipy.stats import rankdata
    return rankdata(-a, method='average')


def picks_for_row(u, t, st, valid, rules):
    cnt, shw, lastc, since, seq = st
    C = [i for i in cnt if valid(i, t)]
    if not C:
        return None
    md = {i: md_score(cnt[i], shw.get(i, cnt[i]), since.get(i, 0)) for i in C}
    md_order = sorted(C, key=lambda i: (md[i], lastc[i]), reverse=True)
    rec_order = sorted(cnt, key=lambda i: -lastc[i])
    krank = {i: min(k + 1, 10) for k, i in enumerate(rec_order)}
    out = {'missdecay': md_order[0],
           'mostclicked': max(C, key=lambda i: (cnt[i], lastc[i]))}
    mdpos = {i: k for k, i in enumerate(md_order)}
    for name, (kind, par) in rules.items():
        if kind == 'repeatq':
            q, f = par['q'], par['f']
            out[name] = max(C, key=lambda i: (q(u, i) * f[krank[i]], lastc[i]))
        elif kind == 'markov':
            T = par['T']; last = seq[-1]
            row = T.get(last)
            if not row:
                out[name] = md_order[0]; continue
            tot = sum(row.values()) + 1.0
            cand = list(C)
            if par.get('succ', True):
                cand += [b for b in row if b not in cnt and valid(b, t)]
            best = max(cand, key=lambda b: (row.get(b, 0) / tot, -mdpos.get(b, 10 ** 6)))
            out[name] = best if row.get(best, 0) > 0 else md_order[0]
        elif kind == 'borda':
            cols = [[cnt[i] for i in C], [md[i] for i in C], [lastc[i] for i in C]]
            if par.get('q') is not None:
                q = par['q']
                if par.get('f') is not None:
                    cols.append([q(u, i) * par['f'][krank[i]] for i in C])
                else:
                    cols.append([q(u, i) for i in C])
            rs = sum(rankdesc(c) for c in cols)
            out[name] = min(range(len(C)), key=lambda k: (rs[k], mdpos[C[k]]))
            out[name] = C[out[name]]
    return out


def build_rules(F, which):
    f = make_f(F)
    q5, q20, qsh = make_q(F, 5.0), make_q(F, 20.0), make_q(F, 5.0, shuffle=True)
    R = {}
    R['Q1v1_repeatq'] = ('repeatq', dict(q=q5, f=f))
    R['Q1v2_repeatq_s20'] = ('repeatq', dict(q=q20, f=f))
    R['Q1ctl_qshuf'] = ('repeatq', dict(q=qsh, f=f))
    R['Q2v1_markov'] = ('markov', dict(T=F['T'], succ=True))
    R['Q2v2_markov_pastonly'] = ('markov', dict(T=F['T'], succ=False))
    R['Q2ctl_Tshuf'] = ('markov', dict(T=shuffled_T(F['T']), succ=True))
    R['Q3v1_borda4'] = ('borda', dict(q=q5))
    R['Q3v2_borda3_noq'] = ('borda', dict(q=None))
    R['Q3ctl_qshuf'] = ('borda', dict(q=qsh))
    return R


# ------------------------------------------------------------------ scoring
def score(df, names, ref='missdecay', B=1000):
    """df: one row per test row: user, slate(set), ci, pick_<name>. Returns table rows."""
    out = []
    users = df.user.values
    uidx, uinv = np.unique(users, return_inverse=True)
    n_u = np.bincount(uinv)
    hr = (df['p_' + ref].values == df.ci.values).astype(float)
    osr = np.array([p in s for p, s in zip(df['p_' + ref].values, df.slate.values)])
    idx = rng_boot.integers(0, len(uidx), (B, len(uidx)))
    nb = n_u[idx].sum(1)
    for nm in names:
        p = df['p_' + nm].values
        h = (p == df.ci.values).astype(float)
        os_ = np.array([x in s for x, s in zip(p, df.slate.values)])
        d = h - hr
        g = np.bincount(uinv, d)
        se = (g[idx].sum(1) / nb).std() * 100
        both = os_ & osr & (p != df['p_' + ref].values)
        hw, hl = int((h[both] > hr[both]).sum()), int((h[both] < hr[both]).sum())
        out.append(dict(rule=nm, n=len(df), LB=h.mean() * 100, onslate=os_.mean() * 100, differ=(p != df['p_' + ref].values).mean() * 100,
                        dLB=d.mean() * 100, se=se, z=(d.mean() * 100 / se) if se > 0 else 0, h2h_n=int(both.sum()), h2h_w=hw, h2h_l=hl,
                        h2h_d=((h[both] - hr[both]).mean() * 100) if both.any() else 0.0))
    return pd.DataFrame(out)


def run_rows(hist, rows, valid, names_needed=None):
    """rows: list of (user, t, slate set, ci, extra). Returns DataFrame of warm rows with picks."""
    F = fit(hist)
    rules = build_rules(F, None)
    st_cache = {}
    recs = []
    for (u, t, sl, ci, ex) in rows:
        if u not in st_cache:
            E = hist.get(u)
            st_cache[u] = user_state(E) if E else None
        st = st_cache[u]
        if st is None:
            continue
        pk = picks_for_row(u, t, st, valid, rules)
        if pk is None:
            continue
        r = dict(user=u, t=t, slate=sl, ci=ci, ex=ex)
        r.update({'p_' + k: v for k, v in pk.items()})
        # Q2 diagnostics: pick not a past click
        r['q2_nonpast'] = pk['Q2v1_markov'] not in st[0]
        recs.append(r)
    return pd.DataFrame(recs), list(rules), F


def r2_rows():
    lab = pd.read_csv(D + 'labels/r2_labels.csv', dtype={'timestamp': np.int64})
    lab = lab[lab.timestamp >= R2]
    g = lab.groupby('event_id')
    ev = g.agg(user_id=('user_id', 'first'), timestamp=('timestamp', 'first'), clicked=('clicked', 'max')).reset_index()
    sl = g.itemID.apply(set).rename('slate').reset_index()
    ck = lab[lab.clicked == 1][['event_id', 'itemID']].rename(columns={'itemID': 'ci'})
    x = pd.read_parquet(D + 'r2in/x_pred.parquet')
    ev = ev.merge(sl, on='event_id').merge(ck, on='event_id', how='left').merge(x, on=['user_id', 'timestamp'], how='inner')
    return ev


def main():
    ev = load_events()
    cat2 = catalog(D + 'r2in/catalog.parquet'); v2 = mk_valid(cat2)
    E2 = r2_rows()
    c2 = E2[E2.clicked == 1].reset_index(drop=True)
    rows = [(u, int(t), s, ci, int((t - R2) // DAY)) for u, t, s, ci in zip(c2.user_id, c2.timestamp, c2.slate, c2.ci)]
    df, names, F = run_rows(ev, rows, v2)
    n_all = len(c2)
    print(f'round 2: clicked x_pred rows {n_all}, warm clicked rows {len(df)} ({len(df) / n_all * 100:.2f} %); warm-scale -> overall x{len(df) / n_all:.4f}')
    # ---- reproduction of 50.74: warm -> missdecay, new users -> prev_round, rest -> r2ad pick
    sub = pd.read_csv(D + 'labels/r2_ours_submitted_model_r2ad.csv')
    subd = dict(zip(sub.rowid, sub.itemID))
    tmax = max(e[0] for E in ev.values() for e in E)
    pc = collections.Counter(e[2] for E in ev.values() for e in E if e[2] is not None and e[2] in cat2 and e[0] >= tmax - 5 * DAY)
    rank = [i for i, _ in sorted(pc.items(), key=lambda x: -x[1])[:50]]
    warm_pick = {(u, t): p for u, t, p in zip(df.user, df.t, df.p_missdecay)}
    hits, nw, nn, nr, hw, hn, hr_ = 0, 0, 0, 0, 0, 0, 0
    for rid, u, t, ci in zip(c2.rowid, c2.user_id, c2.timestamp, c2.ci):
        if (u, int(t)) in warm_pick:
            p = warm_pick[(u, int(t))]; nw += 1; hw += p == ci
        elif u not in ev:
            p = next((i for i in rank if v2(i, t)), subd[rid]); nn += 1; hn += p == ci
        else:
            p = subd[rid]; nr += 1; hr_ += p == ci
        hits += p == ci
    print(f'REPRO full r3 config (warm=missdecay, new=prev_round, other known=r2ad pick): {hits / n_all * 100:.2f}  '
          f'[warm {nw} rows {hw / nw * 100:.2f} | new {nn} rows {hn / max(nn, 1) * 100:.2f} | other {nr} rows {hr_ / max(nr, 1) * 100:.2f}]  '
          f'warm part contributes {hw / n_all * 100:.2f} of the total')
    print(f'r2ad submitted on same rows: {np.mean([subd[r] == c for r, c in zip(c2.rowid, c2.ci)]) * 100:.2f}')
    print(f"q0 {F['q0']:.4f}; f(k) {[round(v, 3) for v in make_f(F).values()]}")
    splits = {'select d1-3': df[df.ex <= 2], 'confirm d4-5': df[df.ex >= 3], 'pooled d1-5': df}
    if MODE == 'repro':
        names = ['mostclicked']
    if MODE == 'select':
        splits = {'select d1-3': splits['select d1-3']}
    pd.set_option('display.width', 250)
    for nm, d in splits.items():
        t = score(d.reset_index(drop=True), ['missdecay', 'mostclicked'] + [n for n in names if n != 'mostclicked'])
        t['dLB_overall'] = t.dLB * len(df) / n_all
        print(f'\n=== round 2 {nm}: warm clicked rows {len(d)}')
        print(t.round(3).to_string(index=False))
        if MODE != 'repro':
            npst = d.q2_nonpast
            onsl = np.array([p in s for p, s in zip(d.p_Q2v1_markov[npst], d.slate[npst])])
            print(f'Q2v1 non-past picks {npst.mean() * 100:.2f} % of rows, their on-slate rate {onsl.mean() * 100 if len(onsl) else 0:.2f} %, '
                  f'hit {np.mean(d.p_Q2v1_markov[npst].values == d.ci[npst].values) * 100 if npst.any() else 0:.2f} %')
    if MODE == 'select':
        return
    # ---- emulation on round-1 pooled events
    cat1 = catalog(D + 'r1in/catalog.parquet'); v1 = mk_valid(cat1)
    for Td in (3, 4):
        T = R0 + Td * DAY
        hist = {u: [e for e in E if e[0] < T] for u, E in ev.items()}
        hist = {u: E for u, E in hist.items() if E}
        rows = [(u, e[0], set(e[1]), e[2], 0) for u, E in ev.items() for e in E if e[0] >= T and e[2] is not None]
        d, names_e, _ = run_rows(hist, rows, v1)
        t = score(d, ['missdecay', 'mostclicked'] + [n for n in names_e if n != 'mostclicked'])
        print(f'\n=== emulation T={Td}: test clicked rows {len(rows)}, warm {len(d)}')
        print(t.round(3).to_string(index=False))
        if MODE == 'repro':
            continue


if __name__ == '__main__':
    main()
