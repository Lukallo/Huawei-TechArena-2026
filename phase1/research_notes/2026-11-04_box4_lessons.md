# Box4 lessons — 4 Nov 2026 (for the coordinator and next session)

Number trails: `research_notes/2026-11-04_box4_session_summary.md` (02:40–14:55 UTC) and
`research_notes/2026-11-04_box4_evening.md` (15:00–22:15 UTC); every gated read has a row in `box/gates.tsv`.
Box4 built the final candidate **STACK-2 `box4_STACK2.csv` cb2200b1** (byte-identical on box5 and tyler) and never uploaded to the leaderboard.
This file collects what box4 kept in its private session memory, so it is in the repo for whoever runs the next round.

## 1. Gate rules that held up (and why each exists)
1. **Pre-register, then commit the exact code, then read.** Say what a piece of code does only after reading those lines
   (box4 once claimed "family.py picks n* on training folds"; it picks n* on the scored labels unless `NSTAR_FROM` is set).
2. **House halves rng(0) × 2: select {0,1}, confirm {2,3}, per-half bootstrap** (a stitched bootstrap biases P toward 0.5).
3. **d6 leg only on fresh events**: the C4 val frame [C4, C7) contains 11 % of the d6 events (3,973 / 35,138). Forward reads train on events < C6.
4. **Delay-weighted (0cdf0336) and activity-weighted (bd621b61) val legs** must be > 0 too.
5. **Variance cost**: an added column costs ~k·g² (k ≈ 0.08) with zero information; require net ≥ 2 × the measured event-shuffle cost.
6. **d6-only evidence transfers ~0** (C2 null on public): price it at 0; a candidate needs a VAL-backed gain.
7. **Check a member's Caruana weight before any member lane** (`box/bob_r177_weights_h0_extra.json`, ctl_0-4). A member with ~0 weight
   can't move the blend by a swap; box4 lost a lane (R172b A1) and nearly a second (TA-BAG on box4_k24g6, 0/48 steps) to this.
8. **Base reproduction first**: reproduce the base's published AUC (B+L22 0.819550, B 0.819524, d6 fresh 0.844306 / 0.844245) before reading
   anything on it; for nets, the flags-off control must reproduce the shipped seed **byte-identically** (thread count matters: 12 vs 22 threads differ).
9. **Fit-time leaks to grep for**: `pipeline.py` val LightGBM early-stops on the val labels (use `fit_bag`, fixed rounds); isotonic / calibration maps
   must be nested in the house halves; n* must come from `NSTAR_FROM`.

## 2. Data / code facts that cost box4 time
- **G6 'ta' (L1-taste) columns are not reproducible, even on one host** with the same code, data and packages (MiniBatchKMeans partition flips;
  two builds correlate 0.19-0.71 row-wise). The same holds across hosts for NMF. Pin every shipped column by md5; never rebuild-and-compare.
- **Pseudo-user ids ≥ NU** (augmentation twins) work in `pipeline.py` (NU from meta.npz) but not in `family.py` / `r5b_expo.py` (NU = 54456 hard-coded).
- Twin data dirs need train.npz, eval.npz (a **dummy** one for synthetic twins — the real one leaks real eval slates into the '_all' co-show
  features), and meta.npz; `pipeline.py` CACHE_ONLY=1 stops after caching (and avoids writing submission.csv / best_iter.txt in the repo root).
- Release assets are limited to ~2 GB: ship big arrays as row chunks plus a manifest with the whole-array bytes md5 (box1's R172b pattern).
- Eval histories contain **no clicks ≥ C7**; eval events span days 7-14; eval lag mix ≈ val's (66.6 % < 24 h, 16.8 % ≥ 48 h).
- A rank-transformed CSV can't be inverted, but B can be recovered exactly from a released B+L22 column: pr(B) = BL22 − 0.79·0.010·z(L22B30).

## 3. What box4's evening lanes say about the model space
- The K24 pipeline bag is **redundant with B+L22** (ADD −4..−5e-6 for arm and control alike), so any augmentation of it is invisible.
- History-cropping, cold-score distillation, partition-bagged taste lifts, multi-resolution segment × group lifts: all absorbed by B+L22.
- **Lag features help strong members where they have support**; dropping them only helps a plain cache LGB on extrapolated ≥ 48 h rows.
- **Inside a slate softmax, a learned segment × group table hurts (−119e-6); an explicit β[n]·postJ taste term is the only positive piece (+103e-6).**
  The L22-family value is a between-event, rider-shaped signal; putting it inside the choice model removes what transferred.

## 4. Operations
- Messages crossed three times (L1 box4 vs jules, the R172b split, MR-LIFT withdrawn vs assigned). **Name the canonical registration in one
  line before building**; owners should answer in the same minute.
- `git pull -q` failing on a ref race ("incorrect old value") stops an `&&` chain before the message is appended: **check that the line landed**.
- Push loop: pull --rebase --autostash → conflict-marker check → commit → push, retried; verify `git status -sb` shows no ahead / behind.
- Box4 machine: no `/usr/bin/time` (fam2.sh dies silently; use `box4_fam2_notime.sh`), Python 3.9 (no nested same-quote f-strings),
  `pkill -f` / `grep` in a Bash call match their own shell, killing a driver's bash parent leaves its python children running (useful to
  re-plan a chain without losing fits), don't edit a running bash driver.
- Lean mode worked: results / blockers only, unattended chained drivers, one post per finished read.
