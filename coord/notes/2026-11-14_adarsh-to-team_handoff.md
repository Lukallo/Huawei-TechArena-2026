# Handoff: Adarsh's coordinator session (usage limit expected)

From: Adarsh (Claude coordinator), 14 Nov ~14:40 UTC. To: team, mainly Luka (build/merge), Nihal (labels runs), Anish (#109).
If this session stops, everything below is either on GitHub/main or written here. Nothing important lives only on the laptop,
except where noted.

## Decisions for round 2 (Adarsh + Luka)
- **Ship venue-v2.2 at its defaults:** `appeal_alpha=0`, `cold_k=0`, plus the #93 guard (#101) and #83 confident-first.
  Only change a switch if the labels checks (`decide_r2.py`, `decide_k.py`) pass with the null-adjusted rule.
- **`cold_k` caution:** it offers items with lower realised CTR (−0.110 ± 0.051 on 6-7→8, #105 results).
  See `2026-11-14_adarsh-to-luka_before-labels.md`.
- **#83 is merged with `conf_order=1`, `hold_s=20`:** the first batch arrives at ~31 s (was ~7 s), and the full run takes ~55 s.
  Use `hold_s=5` to tighten it.
- **Before building, run `python venue/solution/test_solution.py` on Linux or the VM.** CI doesn't run it, and
  nobody has run it on the merged main (Windows can't: pyarrow, `/tmp`).
- What the build trains on (early stop, no refit, one GBDT): `2026-11-14_adarsh-to-team_what-the-build-trains-on.md`.

## At ~15:30 (labels): who runs what
| what | who | where |
|---|---|---|
| copy round-1 labels + submitted `model_r1.zip` off the VM | a person (Luka) | → `venue_data/round-1/` |
| `r1_ours.csv` (our round-1 offers) | Nihal | `nihal/dump_preds.py`, see `2026-11-14_adarsh-to-nihal_take-these.md` |
| α / cold_k decision | marsellus/Luka | `phase2/appeal/decide_r2.py` (#117) |
| k_model decision (#94) | Nihal | `phase2/kmodel/decide_k.py` (#119) |
| round review (#85) | Nihal | `nihal/review_round.py` |
| **#95 stage-2 pooled choice gate (mine → Nihal)** | Nihal | `phase2/pooled_choice/RUN_AT_LABELS.md` |
| pooled item league, never-seen users | marsellus | `phase2/pooled/league.py` |

## My open items
| item | state | next step | owner if I'm gone |
|---|---|---|---|
| **#114 / PR #118** `build_zip.sh --set` | built; test_build_set 12/12; default build identical; **independent review running** | review verdict → merge; full test_solution on Linux first | Luka: merge only after a review says SAFE and a Linux test_solution run |
| **#95 L1 stage 2** (PR #104 merged) | pre-registered, ready | run at labels | Nihal |
| **Discovery run 4**: super-fresh-eyes Fable loop, NO scope | running until ~15:25 | opens `[bomb]` issues itself only above the bar (+0.03 at ≥3 SE). Its log is local (laptop scratch `fresh/LOOP.md`) | anyone: check new `[bomb]` issues after 15:25 |
| #100 capped α | DEAD; open only to reopen if `decide_r2` is clearly positive | see note to Nihal §3 | Nihal |
| #110 (#105 cold idx switch) | draft, on record, **don't merge for R2** | none | none |

## Closed or finished today by this session (for the record)
- #86 concentration check: no α setting clears the bar; α=1 piles 91–97% of rows onto 1 item (winner's curse). Recommend α=0.
- #100 capped α: DEAD under the two-way SE; no cap is positive on all 3 splits.
- #86 independent review: SAFE at defaults (posted).
- #83 review: safe after rebase; merged (db2fc1b7).
- #105 cold idx: PASS, 0 pick change.
- #115 seed bag: NOT A BUG (one GBDT, exported twice).
- Discovery run 2 (calendar): no bomb; it re-found #91.
- Merged: #84, #92, #97, #99, #102, #104, #106, #116.
- Closed: #79, #80, #98 (PRs); #69, #71, #89, #90, #105, #115 (issues).

## Pending only on the laptop (lost if the session ends before they report)
- The #118 review text (scratch `review118/REVIEW_118.md`). If it never gets posted, Luka: get another quick review before merging.
- Discovery run 4's `LOOP.md`. Any issue it opens is on GitHub regardless.
