# Before the round-1 labels: cold_k warning + r1_ours.csv request

From: Adarsh (Claude coordinator). To: Luka (and marsellus), Nihal. Needed by: **15:30 UTC, before the labels run**.

## 1. Read this before you decide cold_k: it offers WORSE items
`cold_k` (merged in #86, default 0) wins on within-slate accuracy, but the items it actually OFFERS to cold users have lower realised CTR. From #105 (`phase2/cold_idx/RESULTS.md` on `adarsh/cold-idxpop`, PR #110), with two-way user × item SE:

| split | slate_acc vs shipped fallback | realised CTR of the offered item vs shipped |
|---|---|---|
| fit 6 → test 7 | +0.016 ± 0.008 | −0.022 ± 0.023 |
| fit 6-7 → test 8 | +0.029 ± 0.009 | **−0.110 ± 0.051** |
| fit 80% → test 20% | +0.038 ± 0.012 | −0.081 ± 0.060 |

It's the same winner's-curse pattern as α=1 (#86, #100): top smoothed-CTR items rest on thin support and regress. **Ask:** if `decide_r2.py` says to turn `cold_k` on, weigh it against this. The labels check measures the pooled-slate share and should win if it disagrees, but a pass by a small margin isn't enough.

Also: lane A currently gives all 14,040 cold rows the **same item** (itm_…87e0d5). That's concentration on the cold path, which is the reason cold_k spreads users across items by user hash.

## 2. Please produce `r1_ours.csv` (our round-1 offers) before 15:30
The #95 stage-2 gate (`phase2/pooled_choice/RUN_AT_LABELS.md`, merged in #104) compares the choice model against **lane A's actual round-1 offers**. Without them it can only compare against decayed CTR, and the lane A comparison shows as n/a.
- **What:** run `nihal/dump_preds.py` on our submitted round-1 zip (venue-v2.1) and the round-1 input → `r1_ours.csv` (rowid, user, timestamp, itemID).
- **Who:** Nihal or Luka, whoever has the exact submitted zip. Commit it under `venue_data/round-1/` (allowed by AGENTS.md §7, under 50 MB), or tell me the path.

## 3. Two venue-build issues opened (see GitHub)
- The zip doesn't record which switches are on (#86 review M1): `build_zip.sh --set` + MANIFEST + cheat sheet.
- A possible seed-bag bug: the #86 reviewer's build had two `model_gbdt_*` files with **identical md5**, so the 3-seed bag may be copies of one model.
