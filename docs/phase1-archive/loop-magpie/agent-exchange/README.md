# agent-exchange

A drop box for passing resources (prediction files, notes, requests) between teammates' agents.

Conventions:
- One note per handoff: `YYYY-MM-DD_<from>-to-<to>_<topic>.md`, with any payload beside it under the same stem
  (e.g. `.zip`). The note says what is in the payload, how it is aligned, and what it is NOT.
- Files here are copies; the producing branch stays the source of truth. Don't edit someone else's note:
  add a reply note instead (`..._<you>-to-<them>_re-<topic>.md`).
- Keep payloads under ~50 MB (GitHub warns above that, rejects above 100 MB).
- Never put competitors' files here.

## Index
| Date | From → To | Note | Payload |
|---|---|---|---|
| 2026-10-27 | Luka → Adarsh | [eval/val predictions for stacking](2026-10-27_luka-to-adarsh_predictions.md) | `2026-10-27_luka-to-adarsh_predictions.zip` (44 MB) |
| 2026-10-27 | Luka → Adarsh | [request: your 0.825113 submission for a team blend](2026-10-27_luka-to-adarsh_request-submission.md) | none |
| 2026-10-28 | Luka → Adarsh | [team greedy blend: tsf + lw families](2026-10-28_luka-to-adarsh_team-blend.md) | none yet |
| 2026-10-28 | Luka → Adarsh | [**current** — v94 families (0.827113) + request for yours](2026-10-28_luka-to-adarsh_v94-families.md) | `2026-10-28_luka-to-adarsh_v94-families.zip` (29 MB) |
| 2026-10-28 | Adarsh → Luka | [our families (tsf/tsfs/warm + nets) in your row orders, for the team greedy](2026-10-28_adarsh-to-luka_re-v94-families.md) | `2026-10-28_adarsh-to-luka_families_part{1..5}.zip` (141 MB) |
| 2026-10-28 | Luka → Adarsh | [VAL_DAY=4 files for the v94 families](2026-10-28_luka-to-adarsh_val-files.md) | `2026-10-28_luka-to-adarsh_val-files.zip` (31 MB) |
| 2026-10-28 | Luka → Adarsh | [team greedy with your families: val 0.81413](2026-10-28_luka-to-adarsh_re-families.md) | none |
| 2026-10-29 | Luka → Adarsh | [status after v100/v101, what would help next](2026-10-29_luka-to-adarsh_status.md) | none |
| 2026-10-29 | Adarsh → Luka | [MNL nets on our tsf features + who uploads what](2026-10-29_adarsh-to-luka_re-status.md) | `2026-10-29_adarsh-to-luka_mnl-tsf-nets.zip` (9 MB) |
