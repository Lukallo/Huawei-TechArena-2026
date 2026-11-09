# R1 TWIN FIDELITY (magpie, 3 Nov ~07:30 UTC)

`tools/loop/mg_r1_fidelity.py`: the same statistics on REAL `data/train.npz` and TWIN v3 `work_c4/twin3/train.npz`.

## Matches (twin = real within noise)
has-click 0.629 / 0.630; one click max per event in both; slot-position CTR flat in both (spread 1.012 / 1.012);
repeat share 0.0259 / 0.0260, repeat CTR 0.293 / 0.295, repeat CTR by history rank 1 / 2-3 / 4-10 / 11-20:
0.324 0.302 0.285 0.269 / 0.318 0.307 0.288 0.274; has-click by gap since previous event (<3 min .. >1 day) flat in both;
residual has-click autocorrelation -0.068 / -0.069; has-click by time bucket / day type flat in both; user has-click
excess variance 0.0195 / 0.0174; activity vs has-click corr ~0 in both; has-click by the slate's repeat count 0..3
0.601 0.714 0.771 0.842 / 0.601 0.715 0.786 0.830.

## Gaps (real != twin), ranked by size
| # | statistic | REAL | TWIN | what the twin lacks |
|---|---|---|---|---|
| 1 | has-click, events with EMPTY history (h_len 0) | 0.429 | 0.548 | a cold-start / first-visit no-click effect |
| 2 | item CTR excess variance (items >= 100 imps) | 1.58e-4 | 0.74e-4 | item intercepts (quality) |
| 3 | corr(item CTR, log impressions) | 0.144 | 0.076 | quality tied to popularity |
| 4 | P(has \| prev has) - P(has \| prev no) | 0.085 | 0.074 | (residual autocorr equal: c_u spread, not state) |
| 5 | has-click by slate popularity quartile (top) | 0.643 | 0.637 | slate-level appeal |

## Pre-tests (residual over combo9, tools/loop/mg_r1_pretest.py ARMS=R1I,R1E, bar +0.00010 4/4)
- Gap 1 is 1.15 % of val events (has-click 0.440 vs 0.631). Event cols h_len, h_len==0, pre-cutoff events, first-event
  flag, slate mean log-popularity (R1E): R250 -0.00001 (1/4), R500 -0.00005 (0/4). DEAD (combo already prices it).
- Gaps 2-3, item intercept: LOO-free pre-C4 item CTR (shrunk), its residual vs log-popularity, within-slate rank, slate
  mean (R1I): R250 -0.00003 (2/4), R500 -0.00010 (1/4); within rare -0.0009. DEAD (heads already carry item CTR / popularity).
- Gaps 4-5 are small and of the same kind (c_u spread, slate appeal), so they were not pre-tested separately.
Not run on box/pretest.py over combo10: both are negative over combo9, which combo10 contains.

Conclusion: the twin misses item intercepts and a cold-start no-click level, and the real ensemble already models both.
On everything that defines the choice process (slots, repeats, time, context, state dependence, has-click spread), the
twin matches real data. No unmodelled signal found by fidelity.
