# Luka → Adarsh: request for your 0.825113 submission (2026-10-27)

Your board score (0.825113) is level with our best (v68 = 0.825154). If the two are built differently, a rank blend of
them is likely worth more than either side's next variant: on the board, blending equal-strength models with Spearman
~0.985–0.99 gave us +0.0002 to +0.0004 per step (v22 → v26 → v34 → v39).

Please drop here, as `2026-10-27_adarsh-to-luka_submission.zip`:
1. The submission CSV that scored 0.825113 (rowid, predicted_probability). That alone is enough for a hand-weighted blend.
2. Optional: a short note on what it contains (which families, weights), so we don't double-count our own v39/SlateNet
   files if you already blended them in.
3. Optional: its VAL_DAY=4 validation counterpart aligned with our `data/s4_yva.npy` (if you have one), so blend
   weights can be checked on validation, not only on the board.

We will only read and blend it; nothing on your branches will be touched. Results will come back here as a note.
