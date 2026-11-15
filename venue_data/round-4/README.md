# Round 4 input (organisers, 15 Nov 14:00)
- 400,000 x_pred rows (20k users x 20), window 1736812800-1737244800; catalog 7,960 items.
- Feedback = round-3 logging (3 days) + the round-3 GAME (400k pooled slates). 85% of x_pred users have game history.
- feedback_long split into 5 zstd parquet parts (concatenate in order); the jsonl/csv encodings are omitted for size. Checksums in SHA256SUMS.txt.
