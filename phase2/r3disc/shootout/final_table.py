import pickle, pandas as pd
T = pd.read_pickle('tab.pkl'); P = pd.read_pickle('paired.pkl')
pols = ['A(1,14)', 'Ag(1,14)>0.02', 'B(0.1,0.1)', 'Bg(.1,.1)>0.5', 'C_h2h', 'D_cons0.7', 'E_tiedecay95']
M = T.merge(P[['bed', 'pol', 'paired', 'pse', 'on_alt', 'diff']], on=['bed', 'pol'], how='left', suffixes=('', '_p'))
beds = list(dict.fromkeys(T.bed))
print('| policy | ' + ' | '.join(beds) + ' |'); print('|---' * (len(beds) + 1) + '|')
lvl = T[T.pol == 'M2'].set_index('bed')
print('| M2 level, % warm (n rows) | ' + ' | '.join(f"{lvl.m2[b]:.2f} ({lvl.n[b]})" for b in beds) + ' |')
for p in pols:
    m = M[M.pol == p].set_index('bed')
    print(f'| {p} LB gain ± SE [h0/h1] | ' + ' | '.join(f"{m.gain[b]:+.2f}±{m.se[b]:.2f} [{m.h0[b]:+.1f}/{m.h1[b]:+.1f}]" for b in beds) + ' |')
    print(f'| {p} paired ± SE; differ % / alt on-slate % | ' + ' | '.join(f"{m.paired[b]:+.2f}±{m.pse[b]:.2f}; {m.diff_p[b]:.1f}/{m.on_alt[b]:.0f}" for b in beds) + ' |')
