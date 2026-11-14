# Common brief, Mithil's night loop (numbers updated each round; last 2026-11-14 23:25 UTC)

## Situation
- Game: each round x_pred has 75,000 rows (5,000 users x 15). ~15 teams each offer ONE valid catalogue item per row; the
  user sees the pooled slate (duplicates merged, ~4.7 items) and clicks one or none. Score = 100 x P(our item is the
  click | slate has a click). Every team offering the clicked item gets full credit. Rounds averaged. Invalid = 0.
- Standing: round 1 us 8th 27.17 (6th 29.93, 4th 32.04, 1st 38.05); round 2 official 48.53 (replay realised 42.40).
  Goal top 6. Low-downside gains first; never risk a 0 round.
- **Round-3 policy (proposed, PR #151, luka/r3-build @ 07c11c8):** settings
  {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}:
  warm users -> the valid past click ranked by the missdecay rule; new users -> the previous round's winning new-user
  item (#149); known users with no valid past click -> lane A. Round-2 replay vs our r2ad: +6.20 +- 0.33 official scale
  (realised 50.74 vs 42.40). Alternative: warm_rule ratio a0 b6 (#150), a statistical tie.
- Ceiling: the same user on an identical slate repeats the click only 52-54 %.

## Two yardsticks (every probe reports PAIRED differences, user-bootstrap SE)
1. **Round-2 labels replay (primary now):** luka/r3-build phase2/r3prep/score_round.py scores an offer file on the
   round-2 labelled pooled slates. A pick that wasn't on the slate counts as a loss there too, so slate-presence
   gains need the h2h / counterfactual check (Anish's honest-yardstick warning on #148).
2. **Round-1 emulation** (harness below): history = pre-round + round-1 events < day T, test = clicked round-1 rows >= T.
   Anchor (shipped mode 2): T=4 on-slate 93.06 / on-slate score 57.69 / LB 53.69 (6,065 rows); T=3 92.70 / 55.75 / 51.68.

## Data and harness (absolute paths, read-only)
- Data: /home/user/ta/data/{r1in, r1lab, r2in, r2lab}, our offers /home/user/ta/data/r1_ours_submitted_model_r1sf.csv, /home/user/ta/data/r2_ours_submitted_model_{r2ad,r2riv,r2m4}.csv
  (r2ad = what round 2 actually scored as; check the round-2 review notes before using another).
- Harness: /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/harness (HARNESS.md; copied from Anish's loop, paths being adapted in round 0).
- Round-3 code (read only): /home/user/ta/night-mithil/venue/solution/{solution.py, bestresp.py}, phase2/r3prep/.

## Bars (fixed before testing; 0-100 points)
- Probe bar (finder -> queue): dLB >= +0.2 at >= 2 SE on the select split.
- Lever PASS (executor): dLB >= +0.3 pooled at >= 2 SE, positive on both splits, shuffled/random control within 1 SE of 0,
  selected on one split and confirmed on the other; count the variants tried (discount: ~80 % of the gain at ~20 variants).
- Bomb: >= +2.0 at >= 3 SE on both splits, replicated by a second executor.
- A gain only in h2h or a calibrated estimate is a BET: report gain, SE, P(gain > 0), worst plausible case.
- Lane A scorer probes (scope 4) use within-slate AUC on pooled slates with the PREREG2 rule
  (phase2/probes/2026-11-14_lanea_auc/PREREG2.md on claude/blissful-hawking-vw73z7) and must then be translated to
  points on the fallback rows before they count for the brief.
- Leak rule: fit only on events strictly before the held-out time; never use a test row's own outcome; features must be
  computable at x_pred time.

## Limits and hard rules
- Work only in your own folder (given in your brief). One heavy job at a time, < 3 GB RAM, < 15 min each, 2 threads;
  about 45 min of work in total. Long jobs: nohup with a done marker.
- No git writes, no GitHub, no venue VM (no ssh/scp/rsync), no submissions, no other teams' code, no network, never
  print more than 2 raw rows, don't kill processes you didn't start. If a tool call is blocked, stop and report.
- Report: <= 15 lines, numbers with SEs, file paths. Details stay in your folder.
