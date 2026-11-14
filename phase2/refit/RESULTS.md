# #109 refit lane A's GBDT on all rows: result = PASS (pre-registered), switch added, default OFF

Anish (Pickle), 14 Nov 2026 14:45 UTC. Bar: `PREREG.md` (commit d79ef1e0, before any run). Outputs: `runs/*.out`.
Run: `python phase2/refit/check_refit.py data/round-1/phase-2-round-1-input --pr79 <checkout of PR #79>`
(about 20-30 s each on 4 cores; run them one at a time, three in parallel took over 7 minutes).

## Paired check through the real `OfferModel.fit` (refit_all − shipped, user bootstrap SE)
| split | seed | slate_acc | within-slate AUC | bar |
|---|---|---|---|---|
| A 80/20 (2,831 slates) | 0 | **+0.0131 ± 0.0056 (z 2.4)** | +0.0087 ± 0.0041 | z ≥ 2: yes |
| B day 8 (4,982 slates) | 0 | **+0.0138 ± 0.0044 (z 3.2)** | +0.0122 ± 0.0031 | z ≥ 2: yes |
| A 80/20 | 1 | +0.0113 ± 0.0058 (z 2.0) | +0.0103 ± 0.0042 | > 0: yes |
| B day 8 | 1 | +0.0060 ± 0.0038 (z 1.6) | +0.0085 ± 0.0027 | > 0: yes |

- Permuted-item control, refit within-slate AUC: 0.5034 (A), 0.4976 (B). Both < 0.52: clean.
- `refit_all=False` is identical to the shipped scorer on every held-out slate, in all six runs.
- The numbers equal the discovery run's (#109) to the last digit, so the switch does what the probe did.

**Verdict: PASS on all four bars.** This is a replication on the same round-1 feedback, not new data.

## Venue build (cloud sandbox, real round-1 dir, not the VM)
| build | GBDT trees | model files | check_local |
|---|---|---|---|
| `main` fc78a845 | 160 | `model_gbdt_0.txt` ca399c82…, `model_state.npz` 17563f17… | – |
| this branch, default | 160 | **same md5s as main** | CHECK PASS 75000/75000, wall 39.2 s |
| this branch, `VENUE_REFIT_ALL=1` | 222 | `model_gbdt_0.txt` df1159b1…, state same | CHECK PASS 75000/75000, wall 45.0 s |

Tests: `test_solution.py` 28/28, `test_market.py` 67/0, `test_anytime.py`, `test_valid.py` pass. `test_slatenet.py`
not run here (no torch in this sandbox; the change doesn't touch it).

## How to turn it on (a person, at build time)
`VENUE_REFIT_ALL=1 bash venue/solution/build_zip.sh DATA_DIR`. The log prints `[venue_offer] VENUE_REFIT_ALL=1` and
`refit_all: member 0 refitted on all N rows, T trees`. It is part of the build cache key. Unset or `0` = shipped model.

## Not done, and limits
- **Not shipped and not decided.** Still needed: the combined check with `appeal_alpha` on round-1 labels
  (`phase2/appeal/decide_r2.py`), an independent review, Luka's or Adarsh's call.
- Seed noise is about half the effect (issue #109), and seed 1 on split B is only z 1.6.
- It brings lane A level with plain smoothed item CTR, not above it (issue #109).
- Round 2+ may train in the "standard" regime (more days of feedback); the refit runs there too but is untested.
- How many of the 75,000 round-1 picks change with the switch on was not measured.
- Like the other build switches (review note M1 on #86), the setting is not recorded in the zip's MANIFEST.
