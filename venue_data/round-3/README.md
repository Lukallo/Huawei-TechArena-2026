# Round 3 input (organisers, 15 Nov 10:00)
- 400,000 x_pred rows (20,000 users x 20 rows, 5 days from 1736380800).
- Feedback: 1,999,900 events over 3 days of organiser logging only (no game history), click rate 0.055, slate size 3.
- Catalogue: 7,783 items.
- `feedback.jsonl` (573 MB) and `feedback_long.csv` (706 MB) are too big for git. Rebuild from the parquet parts:
  `pd.concat([pd.read_parquet(f"feedback_long.part{i}of4.parquet") for i in range(1,5)])`. The original sha256 is in SHA256SUMS.txt.
