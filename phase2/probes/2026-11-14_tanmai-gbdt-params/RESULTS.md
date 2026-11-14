# Results: lane A LightGBM settings on top of #120 (PREREG.md, amended before any run)

**Verdict: DEAD. No variant meets the pre-registered bar.** Keep lane A's current settings.

Baseline (#120 on, 100 trees): within-slate AUC 0.6635 / 0.6641 (split A, seeds 0 / 1), 0.5700 / 0.5745 (split B).
Split A: last 20 % of clicked events, 4,884 slates, 2,925 users. Split B: fit 6 Jan, test 7 Jan, 6,422 slates,
3,338 users. Differences are variant − baseline, user bootstrap (300). Raw output: `run_{A,B}_s{0,1}.txt`.

| variant | dAUC A s0 | dAUC B s0 | dAUC A s1 | dAUC B s1 | bar |
|---|---|---|---|---|---|
| V1 leaves 15 | +0.0009 ± 0.0020 | **+0.0115 ± 0.0030** | −0.0002 ± 0.0020 | +0.0051 ± 0.0028 | FAIL (A z 0.4) |
| V2 leaves 63 | −0.0059 ± 0.0023 | −0.0065 ± 0.0032 | −0.0047 ± 0.0023 | −0.0070 ± 0.0028 | FAIL (worse) |
| V3 min leaf 800 | −0.0041 ± 0.0020 | +0.0019 ± 0.0030 | −0.0016 ± 0.0022 | −0.0019 ± 0.0031 | FAIL |
| V4 L2 30 | +0.0005 ± 0.0019 | +0.0024 ± 0.0027 | −0.0015 ± 0.0020 | +0.0004 ± 0.0026 | FAIL |
| V5 lr 0.025 × 200 | +0.0026 ± 0.0020 | −0.0010 ± 0.0029 | −0.0019 ± 0.0020 | −0.0015 ± 0.0026 | FAIL |
| V6 3-seed bag | +0.0000 ± 0.0017 | +0.0041 ± 0.0023 | −0.0001 ± 0.0016 | −0.0002 ± 0.0023 | FAIL |

## Read
- **Bigger trees hurt** (63 leaves: z −2.0 to −2.6 on all four runs). Don't raise num_leaves.
- **Smaller trees help only when training on one day** (15 leaves: +0.0115, z 3.9 on split B, which fits on 6 Jan
  alone; nothing on split A, which fits on 2+ days). Round 2 trains on more data, not less, so this isn't a
  round-2 lever. If a future build ever trains on a single day, 15 leaves is worth a re-check.
- Regularisation, slower learning rate and a 3-seed bag: noise.
- Caveat: the submitted #120 tree count isn't recorded on main; this used 100 trees (run 6's emulation).
