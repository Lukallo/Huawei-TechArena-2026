# #166 B: D1c / D1d / D1e reads from the round-3 labels (2026-11-15 14:31 UTC)
Luka's `r4extra.py` and `r3labels.py` as is (luka/r3-newmodel), round-3 input, round-3 GAME labels (sha256 2b9777cc…),
OURS = submitted r3c picks. Outputs: `extra_r3.txt`, `kit_r3.txt`. PLAN D1 thresholds applied as written.
| read | value | PLAN D1 rule | fires? |
|---|---|---|---|
| D1c last-pick fidelity P(win=LP \| LP on slate, clicked) | **0.692** (n 106,704; LP from game 0.717, from feedback 0.540) | >= 0.75 and k3 >= 0.9 k0 → raise MD bar to z >= 3; < 0.65 or k3 < 0.8 k0 → rule (a) as is | **neither** (0.65 <= 0.692 < 0.75) → rule (a) as is |
| D1c wear-out k=3 vs k=0 | 0.669 vs 0.711 = **0.94** | (part of D1c) | no wear-out beyond 6 % |
| D1d lock-in | **73.6 %** of clicks repeat an earlier in-round click (87.1 % of clicks with one) | >= 50 % → game click is the key signal (L1 and MC use it; L1 default) | fires, but D1a already made MDE eligible; MDW5 also counts game clicks → no change |
| D1e consensus: single-item warm slates | **17.4 %** of warm rows (warm mean size 2.37) | >= 40 % and CAND n < 300 → L1 | **no** |
Also: fidelity rises over the round (d0 0.605 → d4 0.732) and falls with slate size (s2 0.765 → s5 0.498).
X3 cold item: itm_4b2af150 P(win | on, clicked) 0.318, the best with n >= 200 (= the MDW5 cold pick; Nihal D2).
