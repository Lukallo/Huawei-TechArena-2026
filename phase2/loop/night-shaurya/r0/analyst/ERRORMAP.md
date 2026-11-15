# ERRORMAP: warm rows, missdecay (round-3 config), round-2 labels (analyst r0)

Scope: 29,271 warm rows (clicked x_pred rows whose user has >= 1 valid past click) out of 33,934 clicked rows.
missdecay picks are identical to `solution.py` (`_precompute_reoffer` + `_r3_rules`, r3 config) on 100 % of them.
Columns: rows; share = rows / 33,934 clicked rows (%); hit = missdecay hit rate (%); oracle = some valid past click
of the user won (%); pts_lost = share x (oracle - hit) x 100 / 100, on the 0-100 realised scale.
Totals: warm hit 51.92, oracle 90.11, pts_lost 32.94 (= the whole "other past click won" mass). 8.5 % of clicked rows
(2,896 warm rows) are won by an item that is NOT a valid past click: no warm pick rule can get them.
Reproduce: `python errormap.py` (writes errormap.csv; full output errormap.out).

## Sorted by points lost (segments overlap across dimensions; each dimension sums to 32.94)
| dimension | segment | rows | share | hit | oracle | pts_lost |
|---|---|---|---|---|---|---|
| who won | winner = other past click | 11,177 | 32.94 | 0.0 | 100.0 | 32.94 |
| pick on realised slate | on slate | 29,212 | 86.08 | 52.03 | 90.13 | 32.80 |
| clicks on valid items | 6+ | 21,584 | 63.61 | 53.48 | 94.51 | 26.10 |
| top score | clear favourite | 20,876 | 61.52 | 55.87 | 92.39 | 22.46 |
| valid past clicks on realised slate | 3+ | 12,353 | 36.40 | 32.41 | 91.90 | 21.65 |
| round-2 day | days 1-3 | 18,521 | 54.58 | 50.79 | 88.87 | 20.79 |
| valid past-click items | 6+ | 13,129 | 38.69 | 48.99 | 95.21 | 17.88 |
| time since last click | 3-7 d | 14,204 | 41.86 | 52.77 | 89.97 | 15.57 |
| valid past-click items | 3-5 | 11,527 | 33.97 | 51.18 | 90.45 | 13.34 |
| items x top score | 6+ / clear favourite | 10,451 | 30.80 | 53.47 | 95.90 | 13.07 |
| round-2 day | days 4-5 | 10,750 | 31.68 | 53.88 | 92.23 | 12.15 |
| valid past clicks on realised slate | 2 | 9,839 | 28.99 | 50.59 | 89.47 | 11.27 |
| top score | tied top score | 6,592 | 19.43 | 34.60 | 88.52 | 10.47 |
| time since last click | 1-3 d | 9,542 | 28.12 | 53.76 | 89.95 | 10.18 |
| items x top score | 3-5 / clear favourite | 8,246 | 24.30 | 57.65 | 92.12 | 8.38 |
| clicks on valid items | 3-5 | 5,336 | 15.72 | 43.22 | 81.47 | 6.01 |
| items x top score | 3-5 / tied | 3,281 | 9.67 | 34.90 | 86.25 | 4.97 |
| items x top score | 6+ / tied | 2,678 | 7.89 | 31.52 | 92.49 | 4.81 |
| time since last click | 7 d+ | 2,798 | 8.25 | 39.06 | 89.81 | 4.18 |
| time since last click | < 1 d | 2,727 | 8.04 | 54.24 | 91.64 | 3.01 |
| valid past-click items | 2 | 2,812 | 8.29 | 57.40 | 78.09 | 1.72 |
| items x top score | 2 / clear favourite | 2,179 | 6.42 | 60.67 | 76.55 | 1.02 |
| clicks on valid items | 2 | 1,320 | 3.89 | 50.91 | 72.05 | 0.82 |
| items x top score | 2 / tied | 633 | 1.87 | 46.13 | 83.41 | 0.70 |
| pick on realised slate | off slate | 59 | 0.17 | 0.0 | 79.66 | 0.14 |
| valid past clicks on realised slate | 1 | 7,079 | 20.86 | 87.81 | 87.87 | 0.01 |
| valid past-click items | 1 | 1,803 | 5.31 | 69.50 | 69.50 | 0.00 |
| clicks on valid items | 1 | 1,031 | 3.04 | 65.66 | 65.66 | 0.00 |
| who won | winner = our pick | 15,198 | 44.79 | 100 | 100 | 0.00 |
| who won | winner not a valid past click | 2,896 | 8.53 | 0.0 | 0.0 | 0.00 |

Definitions: "valid past-click items" = distinct items the user clicked before the round that are valid at the row
time (missdecay's candidates); "clicks on valid items" = total clicks on those; "top score" tie = the two best
missdecay scores are equal (then most recent click decides); "time since last click" = row time minus the user's last
click on any item; "valid past clicks on realised slate" = how many candidates the labelled slate actually showed.

## Reading (for finders)
- The pick is on the realised slate 99.8 % of the time (round-2 slates contain our r2 offer, usually the same item), so
  every warm point lost is a choice error among the user's own past clicks; off-slate risk is 0.14 pts.
- The loss is in **multi-candidate rows**: 3+ candidates on the realised slate = 21.65 pts at 32.4 % hit vs 27.2 % for
  a uniform pick among the shown candidates (only +5 over chance); 2 on slate = 11.27 pts at 50.6 % vs 44.7 % uniform.
- **Ties are the weakest pick**: tied top score hits 34.6 % vs 55.9 % for a clear favourite (10.47 pts). The tie-break
  "most recent click" is the lever in that segment (other loops hold ties; ours is the ranking itself).
- **Stale users** (last click 7 d+ before the row) hit only 39 % with the same oracle (4.18 pts).
- Heavy users (6+ candidate items) have oracle 95 % but hit 49 %: the largest single item-count bucket (17.88 pts).
- Days 4-5 hit 3 points higher than days 1-3 (53.9 vs 50.8); keep select/confirm paired, never compare across.
