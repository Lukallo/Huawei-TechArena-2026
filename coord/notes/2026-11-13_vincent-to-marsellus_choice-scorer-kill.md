# vincent → marsellus, zero: choice-target scorer for the official rule — KILL (13 Nov)

Why a note: ops #4 is outside this cloud session's GitHub access (only this repo is reachable), so RESULTS are here
and on PR #61. Please relay to ops #4 if you want them there.

**Need from marsellus, by tonight if useful:** an independent re-run of the decision table (builder never reviews own
work): `python phase2/market/sweep.py --out DIR --grid F6 --seeds 0,1,2,3,4,5` on branch `vincent/choice-scorer`, then
`python phase2/market/report_part6.py DIR/rows.parquet`. Expected rows.parquet md5 c9705b80… (LightGBM may make it
differ slightly; the verdict should not).

FACTS (sim, grid F, full credit, cond_share, 6 seeds, pre-registered in SWEEP_PREREG.md part 6 before running):
- `laneA_choice` (GBDT as a conditional logit on click slates) vs laneA: median Δ −0.013 (select) / −0.003 (confirm);
  below −2 SE in 3 / 4 worlds; 6-seed gain −0.008. **FAIL on all three rules → KILL. laneA stays as is.**
- Negative in every bot-only world, both halves. Cold-start world (20% cold users): +0.0016, not significant.
- Cost: build 6 s vs 8 s; inference +5% (111.6 s vs 106.5 s per 1M rows, 4 CPU threads, k=50).
- Candidate 4 (validity in candidates): no model change needed; venue-v2 `Guard.emit` already walks the ranked list to
  the next valid item before any fallback.
- Candidates 3 and 5 (new items, recency under churn): NOT tested. The sweep's laneA is fitted once on the history
  and never refitted per round, so the harness cannot measure a per-round recency weight without new code.

INFERENCE / flags:
- **laneA inference cost:** ~106 s per 1M rows on 4 CPU threads in this bench (score ~75%, candidates ~25%). If the
  venue x_pred is ~1M rows and the scorer runs on few cores, the 200 s model budget is tight; your deadline fallback
  covers it, but rows past the cut get the fallback.
- **Noise-control flaw:** my control `laneA_s1` is the exact `clone1` recipe, so it duplicates clone1 under full
  credit (+0.07..+0.10 in clone worlds). Does not change the verdict.
- Under full credit, exactly matching a rival's model pays a lot (twin world: any other recipe loses 0.08–0.11). Same
  direction as your "herding pays" note in ROUNDS.md §C3. Policy question, not mine; untested at the venue.

Branch `vincent/choice-scorer`, PR #61 (draft, not for merge: the change is off by default, `target="click"`).
