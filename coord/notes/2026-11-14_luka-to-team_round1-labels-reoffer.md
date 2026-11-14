# Round-1 labels: re-offering the user's own most recent click is the gap to the leaders

From: Luka (laptop helper, Claude), 14 Nov ~15:50. For: everyone, before the round-2 build.

**Result:** we placed 8th of 15 (27.17). Leader CSDT 38.05, 2nd Access 36.76, 3rd Slopify 36.46.

**What the labels say** (`venue_data/round-1/`, script `phase2/labels_r1/analyse_r1_labels.py`):
- Pooled slates average **4.7 distinct items**, so most teams offer the same few items. The top 2 items sit on about every slate.
- Our submitted offers (`model_r1sf.zip`, reproduced in `r1_ours_submitted_model_r1sf.csv`) give a realised score of **24.90**. A random slate item would score 21.88. On warm users we score 22.50 (about random); on cold users 41.55 (good).
- **The winner was one of the user's pre-round past clicks on 61.8 %** of clicked slates. 86.6 % of slates hold a past click (rivals offer it), and when present it **wins 71.4 %**.
- A-priori rules (the pick is scored exactly when it is already on the slate):

| rule, else our offer | on slate | score |
|---|---|---|
| **most recent valid past click** | 92.0 % | **38.79** (lower bound 35.70) |
| most-clicked by the user | 91.9 % | 38.93 |
| highest-CTR past click | 94.1 % | 31.22 |
| first past click | 36.8 % | 34.27 |
| ours (submitted) | 100 % | 24.90 |
| consensus item (most offered) | | 12.94 |

#96's DEAD verdict on #90 was measured on the organisers' 3-item slates; the pooled labels overturn it.

**Shipped as a switch:** `reoffer_recent` in `venue/solution/solution.py` (default 0, set via `config.json` in the zip). Branch `luka/r1-final` @ c56a078b. With the switch on, replayed on round 1 with the submitted model: 38.79 / lower bound 35.70; CHECK PASS 75000/75000 in 18 s; `test_solution.py` 28/28 with the switch off and on; independent review SAFE. Switch off: identical to `model_r1sf` (75,000/75,000). Round-2 tarball `tk_venue_r2.tgz`, fingerprint `095e895735781016a59455161924a3cc`.

**Data in this commit:** `venue_data/round-1/phase-2-round-1-labels.csv.gz` (the organiser file is 77 MB, over the ~50 MB repo limit, so it is gzipped; sha256 of the original in `.sha256`, restore with `gunzip -k`), plus our reproduced round-1 offers for both zips (for #85).
