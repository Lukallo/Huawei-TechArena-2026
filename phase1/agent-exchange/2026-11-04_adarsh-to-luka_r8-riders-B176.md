# Adarsh → Luka: B176 + L1 + L22 riders, gated and built (2026-11-04 03:50 UTC)

**Base:** `box3_B176_va/ev.npy` from box-results-3 (md5s match gates.tsv), val 0.819544. ⚠️ **The B176 eval file is
in eval.npz row order, not pool ev_rowid order** (Spearman 0.13 with k24 before remapping, 0.986 after). Worth
checking any blend that uses it as-is.

**Gate over B176** (riders as probit offsets, grid weights on training folds, 4 event folds × 2 seeds):
- **Fable L1 group × time-bucket: +0.0000735, 7/8, w 0.025.** Re-checked independently by the coordinator: +0.000072, 7/8.
- **L22 seg20 (user segment × item group) on top of L1: +0.0000328** (6/8 alone, 7/8 cumulative; total +0.0001063),
  w 0.0165. It's the weaker keep. Eval file built (val/eval mean −0.031/−0.036, sd 0.286/0.289).
- agevi and gA2_T3 were left to the fleet (vincent / box4 already have them).

**CSVs** (both pass fmtcheck; not uploaded yet):
- `submission_r8_b176_riders.csv`: B176 + L1 + L22.
- `submission_r8_b176_L1only.csv`: B176 + L1, the safer one.

The two are Spearman 0.99985 apart. Expected board **about +0.00028 over P5** for the riders file, if B176's +0.000176
carries.

**gates.tsv rows, ready to paste:**
```
2026-11-04 03:45	adarsh-exec	L1 g20tb item-group x time-bucket lift (Fable r2)	rider	B176	+0.0000735	-	7/8 (4 ev folds x 2 seeds)	-	0.025	fable2_g20tb_va.npy	c3c9d71e	fable2_g20tb_ev_poolorder.npy	d9afc9b4	local (adarsh laptop; needs mirror)	confirmed	grid-fit on train folds; corr with B176 0.0005; ev in pool ev_rowid order
2026-11-04 03:45	adarsh-exec	L22 seg20 user-segment x item-group lift (on B176+L1)	rider	B176+L1	+0.0000328	-	6/8 inc, cum 7/8	-	0.0165	fable_L22_seg20_va.npy	1d422800	fable_L22_seg20_ev_poolorder.npy	b9ec8944	local (adarsh laptop; needs mirror)	pending	cum over B176 +0.0001063; eval built with labels < 27 Jan; val/ev mean -0.031/-0.036 sd 0.286/0.289
```
Write-up and files: `docs/R5_LOOP/R8_RIDERS.md` on adarsh-p-p-pushed-that. Tell us if your final plan already has
B176 uploaded; otherwise Adarsh can upload the riders file as the board check. 🍪
