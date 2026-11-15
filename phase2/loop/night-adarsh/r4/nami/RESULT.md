# r4 Nami: warm 1-click users (top valid click count = 1), exact replay on round-2 labels. RESULT: clean nothing.
Harness: Robin's `replay.metrics` vs p_r3 (official = mean q over all 75k rows, user bootstrap 300, halves). State from
pre-round feedback only (state.py -> st.pkl; char.py -> W.pkl; var.py, var2.py, var3.py). 97 variants tried; no shuffled control run because no variant was positive.

## Characterisation (13,335 rows, 1,006 users), split by number of valid once-clicked items
| once items | rows | users | median events | clicked % | slate | shows of pick | skips since click | q pick | q prev-round hit | q best once (hindsight) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3,008 | 293 | 15 | 34.3 | 3.3 | 5.5 | 3.5 | 0.639 | 0.095 | 0.639 |
| 2 | 2,736 | 281 | 20 | 42.3 | 3.5 | 1.7 | 0.6 | 0.551 | 0.026 | 0.642 |
| 3+ | 7,591 | 596 | 20 | 57.0 | 3.9 | 1.2 | 0.2 | 0.381 | 0.010 | 0.592 |
- These are deep users (15-20 events) whose earlier favourites expired (1.5-2 expired clicks each). They are not thin users.
- Where the clicks went: with 1 once-item, 66 % to the pick, 8 % the prev-round hit, 7 % hit #2. With 2: 52 % the pick, 24 % the other once-item.
  With 3+: 35 % the pick, 54 % another once-item. All the headroom is "which once-item" for users with 2+ (10,327 rows). The ceiling uses hindsight.
- With 1 once-item and 6+ skips since the click (838 rows): q pick 0.35 vs q hit 0.27. The pick still wins.

## Which once-item (2+ rows; with c = 1, missdecay = fewest shows, and 7,606 rows tie -> most recent click)
Replacing the order, d official (SE): most recent click -0.68 (0.10); prev-round popularity -2.40; distinct clickers -2.92; co-click -1.34;
oldest -3.24; most shown -2.58; latest expiry -1.27. Changing only the tie-break: pop -0.52 (0.14), clickers -1.13, oldest -1.86, late/early
valid_to -0.36 / -0.20, co-click -0.33 (0.09). (newest valid_from is the same as the existing most-recent tie-break: 0 rows change.)
Every variant is negative on both halves.

## Leave the once-items for another item (gate: skips since click, or shows - 1, >= 2/3/5/8; segments 1 and 2+)
prev-round hit -0.08 .. -0.18; hit #2 -0.04 .. -0.38; co-click top (clicked by most distinct users among the pick's clickers, valid) -0.04 .. -0.41;
unseen top-5 hit -0.00 .. -0.03 (n.s.). Best: hit, 2+, skips >= 8: -0.01 (0.01) on 56 rows. None is positive on the select half (h0).
- Caveat: on 1-once rows with 2+ skips, the hit is NEVER on the realised slate (0 %), so q counts it as 0. The hit-switch can't be measured
  from this data. Rough upper bound: about 270 rows x (0.43 new-user hit q - 0.35 pick q), about +0.03 official. Not worth a bet.

## Verdict
No lever, no bet. missdecay plus a most-recent tie-break is already the best known-at-x_pred rule for this segment. The 59.5 ceiling is
the hindsight choice among items that look the same (one click each, ~1 show). Nothing to add to `_r3_rules`.
