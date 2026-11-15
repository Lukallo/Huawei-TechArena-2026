# HARNESS_R2: round-2 replay on the labels (Robin, loop round 3)
H = C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin/

## The table: `H/replay_r2.pkl` (75,000 rows, one per round-2 x_pred row, ~1 s to load)
Columns:
- Row: rowid, user, ts, event_id (the labelled event), slate (tuple), click (item or None), clicked, n_slate.
- Segment, from the round-2 input feedback at the row's time: `seg` is one of 'new user' (no events), 'seen, never
  clicked', 'all clicks expired', 'warm 1-click' (top valid count = 1), 'warm tie' (top count >= 2, tied),
  'warm clear fav'. Also topcnt, ntop, day (0-4), early36 (first 36 h after the first x_pred time), half (md5 user split).
- `q`: dict item -> modelled P(item chosen | slate, click) for every item on the slate. This is the official-scale
  weight; an item not on the slate counts 0.
- Picks (p_*):
  - p_r3: round-3 config (#151, no alt_hits)
  - p_r2ad: our submission
  - p_m2: mode 2
  - p_nu: m2 + new_user_item
  - p_e36: #153 with warm_early_h 36
  - p_r3_alt / p_e36_alt: the same two with alt_hits ['itm_80aaf0d0...', 'itm_ec1704e0...']
Companion: `H/ceil_r2.pkl` (rowid -> per-row ceilings qfu, qfd, qrow, qmax; see ERRORMAP_R2.md).

## metrics() for any alternative pick dict
```python
import sys; sys.path.insert(0, 'C:/ta/night-adarsh/phase2/loop/night-adarsh/r3/robin')
from replay import R, metrics
alt = dict(zip(R.rowid, R.p_r3)); alt['r2_000123'] = 'itm_...'      # any {rowid: item}; missing rows score 0
metrics(alt)                      # vs p_r3 by default; base= column name or dict; mask= bool array to restrict rows
```
It returns:
- rows, differ
- realised: real, real_base, d_real, se_real (clicked rows; pick == click)
- official: off, off_base, d_off, se_off (mean of q over all rows)
- d_off_h0 / d_off_h1 (user halves)
SEs are a user bootstrap (300). A call takes about 2 s. `python H/replay.py` prints the reproduction table (replay_out.txt).
Decision rule (BRIEF_R3BASE): 2.5-3 SE on the official scale, and both halves positive.

## How it was built (rebuild about 6 min)
1. Data copy `H/d_r2/`: r2in catalog, x_pred, round_config; feedback.jsonl and feedback_long.csv gunzipped; labels_r2.csv.
2. Picks: `python H/run1.py H/s151 H/d_r2 H/out/p_<name>.csv '<config json>' H/p_ro.py` with RO_OUT=H/out/ro_<name>.json.
   - Runs a solution copy (s151 = C:/ta/r3build build, s153 = C:/ta/r3early build) with **no lane-A model** (none on
     this laptop) and dumps ro_key (the re-offer / r3-rule pick per row).
   - `python H/combine.py <names>`: ro_key where set, else our r2ad offer as the lane-A proxy (3,370 rows: known users
     with no valid click) -> out/c_<name>.csv. Those r2ad lane-A picks already contain the alt_hits swap.
   - `python H/undo_alt.py <names>`: reverts the 936 swapped rows to the other hit, giving pure lane A -> out/n_<name>.csv.
     The result reproduces Luka's numbers exactly (below), so c_* = "+ alt_hits" and n_* = without.
3. `python H/official_q.py` (about 4 min, LightGBM, 4 threads): port of Luka's official/feat.py + item.py -> wq2.pkl,
   evq2.pkl. E[q_ours] over all rows is 48.99 (official 48.53; Luka's item model also gives 48.99).
4. `python H/build_replay.py` -> replay_r2.pkl. `python H/errmap_r2.py` -> errmap_r2.csv.

## Reproduction (vs r2ad; realised / official-scale diff, SE)
| pick | realised | d realised | official (q) | d official (SE) | Luka |
|---|---|---|---|---|---|
| r2ad | 42.40 | - | 48.99 | - | 42.40 / 48.53 |
| mode 2 | 42.87 | +0.47 (0.19) | 49.34 | +0.35 (0.11) | 42.87 |
| + new_user_item | 46.53 | +4.14 (0.41) | 52.13 | +3.14 (0.28) | 46.53 |
| + missdecay (r3 config) | 50.74 | +8.34 (0.55) | 55.17 | **+6.18 (0.34)** | 50.74, +6.20 (0.33) |
| r3 + warm_early_h 36 vs r3 | 51.21 | +0.47 (0.09) | | +0.14 (0.05), halves +0.12 / +0.16 | +0.47 / +0.14 |
| r3 + e36 + alt_hits vs r3 | 51.36 | +0.62 (0.10) | | +0.29 (0.07), halves +0.26 / +0.32 | +0.62 / +0.27 |
| r3 + alt_hits vs r3 | 50.89 | +0.15 (0.05) | | +0.15 (0.05) | +0.15 |
Caveat: lane-A rows are r2ad's lane-A output with the alt_hits swap undone by rule. Any alternative that changes
lane-A rows needs its own lane-A picks.
