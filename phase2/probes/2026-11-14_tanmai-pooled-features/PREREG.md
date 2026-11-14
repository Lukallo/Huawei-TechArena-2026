# Pre-registration: lane A "whole" / "skip" feature groups on the pooled round-1 slates

Tanmai (with Claude), 14 Nov ~17:45. Committed before any variant was run.

## Why
On the pooled round-1 slates (round-2 input), lane A scores within-slate AUC 0.774 (Mithil's probe 96c71d73,
`pooled.py`), and the winners are mostly the user's past clicks: run 8 found win rate rises with the user's click
count on the item (14 % at 1 click → 82 % at 7+) and falls with skips. Lane A's default features have `in_hist` /
`clicks_ago` over the last 20 clicks, but the per-item click count over the whole history and the per-item skip count
sit in two opt-in groups that were switched off after synthetic-data tests and never tried on pooled real data:
- `whole`: aff_all, n_clk_all, **in_hist_all** (user × item click count, last 256 clicks), cooc_all
- `skip`: user_skip_rate, user_noclick_rate, **cand_neg_cnt** (user × item skip count), aff_neg_all

## Harness
Mithil's `pooled.py` (copied unchanged as `pooled_mithil.py`, with `catboost_run.py` from his branch for loading),
on the round-2 input (sha256 of feedback.jsonl matches round_config). Lane A `OfferModel(lib="lgb", device="cpu")`,
standard regime; test histories from the training period only (clicks + negatives). One-click test slates with ≥2
items. Metric: within-slate AUC (primary) and slate_acc, paired variant − base, 1,000-draw user bootstrap.
Splits: `8020` (last 20 % of events by time) and `day13` (test = 13 Jan). Seeds 0 and 1.

## Variants (settings only, no code change)
| id | OfferModel(extra=...) |
|---|---|
| base | () (shipped default) |
| W | ("whole",) |
| K | ("skip",) |
| WK | ("whole", "skip") |

## Pass bar (per variant)
1. AUC difference ≥ 2 SE on **both** splits at seed 0.
2. AUC difference > 0 on both splits at seed 1.
3. slate_acc difference not below −1 SE on either split at seed 0.
Anchor check: base must reproduce Mithil's lgb slateAUC (0.7742 on 8020 / 0.8125 on day13 at seed 0) within ±0.003,
else the run is void. Three variants are tested; condition 2 guards against a chance pass.
PASS → report on #123 / to Luka as a build-setting candidate (needs a build switch + check_local before shipping).
