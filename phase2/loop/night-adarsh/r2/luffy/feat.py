# Build per-row features for warm clear-favourite rows (unique top valid click count >= 2), T=2/3/4 frames.
import collections, math, numpy as np, pandas as pd
H = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r0/robin/'; O = 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r2/luffy/'
R0 = 1736380800; DAY = 86400
ev = pd.read_pickle(H + 'ev.pkl')
cat = pd.read_parquet('C:/ta/data/r1in/catalog.parquet', columns=['itemID', 'valid_from', 'valid_to'])
cv = dict(zip(cat.itemID, zip(cat.valid_from, cat.valid_to)))
valid = lambda it, ts: (lambda v: v is not None and v[0] <= ts < v[1])(cv.get(it))
for Td in [2.0, 3.0, 4.0]:
    T = R0 + int(Td * DAY)
    rows = pd.read_pickle(H + f'rows_T{Td}.pkl')
    rows = rows[rows.anc.notna()]
    # global item trend from pooled round-1 history: win share (clicks/shows) in last day vs earlier
    sh_l = collections.Counter(); cl_l = collections.Counter(); sh_e = collections.Counter(); cl_e = collections.Counter()
    for u, E in ev.items():
        for (ts, sl, c, r1, rowid, ours) in E:
            if ts >= T: break
            if not r1: continue
            S, C = (sh_l, cl_l) if ts >= T - DAY else (sh_e, cl_e)
            for it in sl: S[it] += 1
            if c: C[c] += 1
    st = {}
    for u in set(rows.u):
        cnt = collections.Counter(); last = {}; first = {}; seq = []; shown_since = collections.Counter(); solo = collections.Counter()
        r1c = collections.Counter(); shows = collections.Counter()
        for (ts, sl, c, r1, rowid, ours) in [e for e in ev[u] if e[0] < T]:
            for it in sl:
                shows[it] += 1
                if c is not None and c != it: shown_since[it] += 1   # skips since last click (reset on click)
            if c:
                fam = [it for it in sl if cnt[it] > 0]
                if cnt[c] > 0 and len(fam) == 1: solo[c] += 1
                cnt[c] += 1; last[c] = ts; first.setdefault(c, ts); seq.append(c); shown_since[c] = 0
                if r1: r1c[c] += 1
        st[u] = (cnt, last, first, seq, shown_since, solo, r1c, shows)
    rec = []
    for r in rows.itertuples():
        cnt, last, first, seq, ss, solo, r1c, shows = st[r.u]
        vv = sorted([i for i in cnt if valid(i, r.ts)], key=lambda i: (-cnt[i], -last[i]))
        if len(vv) == 0: continue
        fav = vv[0]; c1 = cnt[fav]; ru = vv[1] if len(vv) > 1 else None; c2 = cnt[ru] if ru else 0
        if not (c1 >= 2 and c1 > c2): continue
        vseq = [i for i in seq if i in set(vv)]
        mr = vseq[-1]
        tot = sum(cnt[i] for i in vv); p = np.array([cnt[i] for i in vv]) / tot
        ent = float(-(p * np.log(p)).sum())
        k_since = len(vseq) - 1 - max(k for k, i in enumerate(vseq) if i == fav)  # clicks since last fav click
        l5 = collections.Counter(vseq[-5:])
        rec.append(dict(rowid=r.rowid, u=r.u, ts=r.ts, click=r.click, slate=r.slate, r3=r.r3, anc=r.anc, fav=fav, ru=ru, mr=mr,
                        c1=c1, c2=c2, nd=len(vv), tot=tot, ent=ent, share=c1 / tot, k_since=k_since,
                        age_fav=(r.ts - last[fav]) / DAY, age_ru=(r.ts - last[ru]) / DAY if ru else np.nan,
                        ru_more_recent=int(ru is not None and last[ru] > last[fav]), fav_l5=l5[fav], ru_l5=l5[ru] if ru else 0,
                        mr_l5=l5[mr], skips_fav=ss[fav], solo_fav=solo[fav] / max(c1 - 1, 1), r1c_fav=r1c[fav], r1c_ru=r1c[ru] if ru else 0,
                        shows_fav=shows[fav], ctr_fav=c1 / max(shows[fav], 1),
                        g_l=(cl_l[fav] + 1) / (sh_l[fav] + 5), g_e=(cl_e[fav] + 1) / (sh_e[fav] + 5), gsh_l=sh_l[fav],
                        n_hist=r.n_hist, fpool=r.fpool_r3, day=(r.ts - R0) // DAY))
    df = pd.DataFrame(rec); df['T'] = Td
    df.to_pickle(O + f'cf_T{Td}.pkl'); print(Td, len(rows), 'clear-fav rows', len(df), 'r3==fav %.1f' % ((df.r3 == df.fav).mean() * 100),
                                            'anc==fav %.1f' % ((df.anc == df.fav).mean() * 100), flush=True)
