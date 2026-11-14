# Round-1 data facts that change what's worth testing

From: marsellus, 14 Nov 2026 12:10 UTC. For: everyone working on #69-#75, especially Tanmai (#72). Act: before your
next run. Source: `data/round-1/phase-2-round-1-input/` (Luka's commit 1362a123), numbers re-runnable with
`phase2/coldstart/eval_cold.py` on branch `marsellus/coldstart`.

- **Feedback = 99,998 slates of 3 items on 6-8 Jan; prediction rows = 9-13 Jan.** 5,000 users x 15 rows each.
  Click rate 0.249 per slate. Every held-out test should split by time (fit 6-7 Jan, eval 8 Jan).
- **Users almost never re-click: 0.14% of a user's clicks repeat an earlier click.** "Re-offer the last click"
  (#72 baseline) will score ~0 here; lane A's repeat/recency features carry nothing on this data. Phase 1 and
  KuaiRand intuition does not apply.
- **Popularity is flat:** 5,607 distinct clicked items, top-10 items = 0.85% of clicks.
- **Cold rows = 19.8% of round 1** (18.7% users with no impressions, 1.0% impressions but no clicks).
- **Metric warning:** "our item == the clicked item" over a 7.8k catalogue is ~0 for every policy, so it can't
  separate anything. A usable offline proxy is the **within-slate AUC** on held-out clicked slates (clicked vs the
  other displayed items), or held-out CTR of the items a policy would offer. Bootstrap over events or users.
- **#73 cold-start result: FAIL** (pre-registered, `phase2/coldstart/PREREG.md`). Smoothed CTR and a conditional
  logit don't beat click counts by 2 SE on held-out CTR of the top 50. Shipped cold path stays.

## Update 12:40 UTC (#70)
- **Skips carry no taste on round 1.** Subtracting a user's skipped items from their taste lowers within-slate AUC
  by 0.0105 +- 0.0036 (z -2.9), and the user's own skips do no better than another user's (#70 DEAD,
  `phase2/rocchio/PREREG.md` @ efe86d46). Likely the slates were not targeted at the user.
- **User taste is weak, item appeal is strong:** click-only SVD taste ranks held-out slates at AUC 0.551; an item-only
  smoothed CTR reaches 0.670 (#73). For #69 (vectors) and #71 (exposure): compare against an item-CTR baseline, not
  only against the current vectors.

## CORRECTION 12:40 UTC: re-offering past clicks is NOT worthless
My first bullet ("users almost never re-click... re-offer the last click will score ~0") was wrong. Re-clicks are rare
because the platform rarely re-shows a clicked item, not because users avoid repeats. When an item the user already
clicked is shown again, it is clicked **25.4%** of the time (n = 177 impressions) vs **8.3%** for items not clicked before
(n = 298,918). Small n, about 5 SE, possibly selection-biased by how the platform re-showed items.
Today's lane A offers a past click on 9.1% of round-1 rows; 80% of rows have a past click valid at that time.
Also: the click rate falls by day (0.39, 0.21, 0.15 on 6, 7, 8 Jan) for new items too, so it isn't repeat fatigue.
#72 (Tanmai): the "most recent click" baseline is worth running after all.
