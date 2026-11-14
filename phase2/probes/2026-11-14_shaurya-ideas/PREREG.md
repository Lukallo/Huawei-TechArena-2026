# Four untried recommender ideas vs mode 2 on the round-2 emulation (Shaurya, 14 Nov 2026, written before any run)

The git commit time of this file is authoritative: it was pushed before `ideas.py` ran on the labels.

**Why:** Shaurya asked for research on recommender methods the team hasn't used, applied one per branch and ranked
the way the team ranks re-offer policies. The ideas come from a literature pass:
- empirical-Bayes CTR shrinkage (winner's curse);
- dynamic Gamma-Poisson CTR (Agarwal et al., WWW 2009);
- MNL choice with an outside option (Grant & Leslie, JMLR 2023);
- per (user, item) fatigue (Ma et al., WWW 2016; rebounding bandits).

A fifth idea, picking variance by leaderboard standing, is a strategy for the leads, not a pick rule, so it isn't
scored here.

## Harness: the team's, unchanged
`mode3_check.py` (Tanmai, `tanmai/mode3-check` @ 35f400d6) on `venue_data/round-2/phase-2-round-2-input`
(`luka/round1-labels`), with the round-1 catalogue for validity windows.
- History: all pooled feedback strictly before 12 Jan 00:00 UTC.
- Test: the clicked pooled slates of 12 and 13 Jan, for users with at least one past click that is valid at the
  row's time (12,121 rows).
- A pick scores 1 iff it is the clicked item.
- Paired differences, with a user bootstrap of 1,000 draws (seeds 50 + b).

Reproduced before writing this file: M2 0.5113 / 0.5223 and TD +0.0054 ± 0.0021 (z 2.6), identical to Tanmai's
RESULTS.md.

## Policies
Each one picks among the user's valid past clicks; ties go to the latest click last. `cnt` is the user's click count
on the item, `dec` the decay-0.95 count (as TD), `last` the time of the last click.

| branch | key (max) | new ingredient |
|---|---|---|
| (anchor) M2 | (cnt, last) | — |
| (anchor) TD | (cnt, dec, last) | tie_decay, passed |
| `shaurya/idea-ebctr` | (cnt, eb, last) | `eb` = Beta-binomial posterior mean of the item's pooled CTR before 12 Jan, prior by method of moments over items with ≥ 5 impressions |
| `shaurya/idea-dynctr` | (cnt, dyn, last) | `dyn` = the same, with every impression and click discounted by 0.8 per day before 12 Jan (a fixed-rate Gamma-Poisson drift), prior fitted on the discounted counts (items with ≥ 2 discounted impressions) |
| `shaurya/idea-fatigue` | (cnt, −rej, dec, last) | `rej` = times the user was shown the item and didn't click it, after their last click on it |
| `shaurya/idea-mnl` | (u, last) | `u` = conditional logit over the candidates. Features: log1p cnt, dec, log1p days since the last click, logit eb, log1p rej, standardised. Fitted with ridge 1.0 on the clicked pooled events of 10–11 Jan whose winner is among the user's as-of valid past clicks. Training features are as-of the event, with the item CTR computed from data before 10 Jan. |

The MNL's outside option (no click, or another item) has the same utility for every candidate in one row, so it
can't change the argmax among past clicks. The pick reduces to the conditional logit, and the outside option is not
fitted.

## Decision rules (fixed now)
- **PASS vs M2** (the bar TD passed): pooled Δ vs M2 > 2 SE, with a positive point estimate on both days.
- **Worth proposing over TD:** PASS, and also pooled Δ vs TD > 2 SE.
- **Control:** M2 with random tie-breaks, as in the harness, which should come out negative. The ranking is by
  pooled Δ vs M2.
- Reported, not deciding: head-to-head where the picks differ and both items are on the slate, the share of picks
  that differ, and the on-slate rates.

## Limits (known before the run)
- Discovery run 10 (Adarsh) swept 171 override rules on top of mode 2 + tie_decay with no survivors. Some of these
  ideas may already be inside that sweep (its log is on a laptop), so a negative here is a replication, not news.
- The round-2 labels aren't out yet: this is the round-1 emulation the team uses.
