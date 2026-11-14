# r1 bomb (the game: rival offers + best response). Verdict: no bomb, both hypotheses dead.
Rival breakdown (round 1, 75k rows; rival items = pooled slate minus our offer, features from pre-round history):
slate 4.74, 3.74 distinct rival items/row. Rival item-slots: global #1 hit 20.0% (on 99% of rows), other global top-5 32.9%
(#2 on 76%), top-20 7.8%, user's most-clicked 14.8% (covers the fav on 86.6% of rows where we did not offer it),
other past clicks 15.2% (runner-up covered 38.1%), day-popular 3.4%, shown-never-clicked 0.5%, other 5.3%.
Win shares: fav 32.9%, other past 25.6%, hits 37.7% (win rate per offer: fav 18.8, other past 14.3, hits ~5).
Dominant rival policies: (1) re-offer most-clicked/most-recent past click, (2) global popularity #1/#2, (3) model picking
another past click, (4) misc. Round-1 slate scores: fav 30.45, most recent 30.36, runner-up 12.26, ours 24.90.
Projection: within user, each extra other past click on the slate costs P(fav wins) -8.24 (0.61) pts; same for every
fav-offering team, no relative effect. Fav beats runner-up head-to-head in every nv bin when both shown.
H1 most-recent when fav and recent both predicted covered (f_pool>=.5): dLB -1.28 (0.30) T=3 / -1.98 (0.34) T=4; random -0.81/-0.99.
H2 crowded predicted slate (>=2 other covered past clicks) -> most recent: -2.20 (0.30) / -3.17 (0.37); random alt -3.23/-4.04.
Files: rivals.py rivals_out.txt cond.py cond_out.txt emu_h.py emu_out.txt fe.py fe_out.txt r1rows.pkl
