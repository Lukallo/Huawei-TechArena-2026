# Round 3 input (organisers, 15 Nov 10:00)
- 400,000 x_pred rows (20,000 users x 20 rows, 5 days from 1736380800).
- Feedback: 1,999,900 events over 3 days of organiser logging only (no game history), click rate 0.055, slate size 3.
- Catalogue: 7,783 items.
- `feedback.jsonl` (573 MB) and `feedback_long.csv` (706 MB) are too big for git. Rebuild from the parquet parts:
  `pd.concat([pd.read_parquet(f"feedback_long.part{i}of4.parquet") for i in range(1,5)])`. The original sha256 is in SHA256SUMS.txt.

# Round 3 labels (organisers, released ~13:40)
- `phase-2-round-3-labels.GAME.parquet` (10 MB): the round-3 GAME only (timestamp >= 1736380800). These are the 400,000 pooled slates
  (one per x_pred row; distinct items offered by all teams) with the clicks: 1,017,862 lines, 110,201 clicked events.
  Join to x_pred on (user_id, timestamp). Start here.
- `phase-2-round-3-labels.part{1..4}of4.parquet`: the full organiser file (6,996,965 lines = the 3 logging days + the game),
  split for git. Concatenate in order. The checksums, and that of the original 826 MB CSV, are in `SHA256SUMS_labels.txt`.
- Round-3 leaderboard: we scored 52.96 (12 of 15 teams at 51.9-53.7, top 53.71); 6th overall, tied, 45.41.
