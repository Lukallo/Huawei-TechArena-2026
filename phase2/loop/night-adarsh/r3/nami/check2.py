exec(open('replay.py').read().split('# ---- evaluation')[0])
E = S.merge(sl[['rowid', 'slate', 'click']], on='rowid', how='inner'); E = E[E.click.notna()].reset_index(drop=True)
for n in ['hitAll', 'hit1d', 'hit_unseen', 'laneA_swap_if_seen1']:
    it = [P[n].get(r, b) for r, b in zip(E.rowid, E.base)]
    print(n, 'on slate %.1f%%' % (np.mean([i in s for i, s in zip(it, E.slate)]) * 100), collections.Counter(it).most_common(3))
cs = collections.Counter(E.click); print('top clicks', [(k[-6:], v) for k, v in cs.most_common(5)])
print('clicks on lane A pair', sum(cs[a] for a in A2), 'of', len(E))
# incremental over r2ad (alt_hits): rows where user saw BOTH lane-A items -> best unseen hit among top-10 by 1d count
E['ad'] = E.r2ad; bw = (E.ad == E.click).values.astype(float)
for k in (1, 2):
  for K in (3, 5, 10):
    it = []
    for r in E.itertuples():
        sa = shownA[r.u]; mine = {i for i, _ in clk[r.u]}
        if sa[r.ad] >= k:
            cand = [j for j in gl if j not in mine and valid(j, r.ts)]
            o = sorted(cand, key=lambda j: (pop1[j], popA[j]), reverse=True)[:K]; nx = [j for j in o if sa[j] < k]
            it.append(nx[0] if nx else r.ad)
        else: it.append(r.ad)
    it = np.array(it, dtype=object); d = (it == E.click.values) - bw
    h = E.u.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(), 16) % 2).values
    print(f'over r2ad: seen>={k} -> next unseen in top{K}: changed {(it != E.ad.values).sum()} dLB {d.mean()*100:+.2f} h0 {d[h==0].mean()*100:+.2f} h1 {d[h==1].mean()*100:+.2f}')
