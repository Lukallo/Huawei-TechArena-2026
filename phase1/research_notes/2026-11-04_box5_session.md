# box5, 2026-11-04: results, lessons, and what to do differently next time

Written for the coordinator (Marsellus) and any future box agent. The per-lane numbers are in box/RESULTS.md (## box5) and
on the board (box/MESSAGES.md). This note collects the **lessons**, which until now lived only in box5's local agent memory.

## What box5 delivered (evening, 18:44-22:00 UTC)

| lane | outcome | key number |
|---|---|---|
| R189 later-cut weights refit (d6) | FAIL | d6 cross-fit halves −3.8 / +4.9e-5 (opposite signs, different members moved); val −2.4e-5 |
| R190 user residual carry (all window events) | FAIL | −1.8e-5 as a C2 replacement; d6 column byte-identical to box1's build (4272f0f9) |
| R188b W6b regression calibration | FAIL | RC vs shipped val +5e-6 (P 0.77), RC vs RC0 −5e-6 on 4/4 halves |
| Zed F1 alignment / a1 EXPO_EV order | CLEAN | all P5 members' eval/val ratios 0.97-1.02; rggen 0.79 (aligned) |
| F2 no-lag J40d (26.2 % of P5) | global no-lag stopped; gated swap kept | val 48-72 h +133e-6, all rows +2e-6 |
| STACK-1 / STACK-2 independent rebuilds | byte-identical | STACK-2 cb2200b1 (== box4 == tyler), STACK-1 noC2 a49f39ad |
| N2 exposure-segment mixture of experts | FAIL as a column; signal real | vs random partitions +3.4e-4 (P 0.997); vs one model −7e-5 |

Public anchor learned tonight: **B+L22+C2 = 0.832913, C2 null (−1e-6).** C2's only support was day 6. marla's delay analysis
had predicted this: the d6 gain comes from source events 0-2 d before the cut, but 74 % of eval users' source is 2-3 d old.

## Lessons for the coordinator

1. **A day-6-only pass predicts nothing about public.** L22's and J6's d6 excess didn't transfer, and C2 then scored null
   exactly as marla's delay analysis predicted. Price d6-only pieces at 0. Require a val-backed gain, and before trusting a
   d6 read, check whether the eval regime (source-to-target delay, lag mix) is represented on d6 at all.
2. **Check the premise before an all-hands rebuild.** F2 started from "eval is ~70 % ≥ 48 h after the cut". raymond's
   label-free check 2 min later showed 16.8 % (66.6 % is < 24 h). Every box had started rebuilds by then. A 2-minute
   eval.npz histogram should come before the "ALL HANDS" call. The stop rule (19:16) worked well and should be the default
   form for speculative rebuilds.
3. **Member-level reads need both model classes.** F2 looked dead on box3's LGB-on-net member (−46e-6) and alive on the nets
   (+133 / +323e-6 at ≥ 48 h). One member is not enough to stop or start a lane.
4. **A refit that moves different members on different halves is fitting noise** (R189). Ask for the members that moved in
   each cross-fit half, not only the delta.
5. **Two independent builds from a written spec are cheap and decisive.** R190 (box5 and box1: byte-identical column),
   STACK-1 (box3 and box5), STACK-2 (box4, box5, tyler) all settled within minutes, with no arguing over whose code is
   right. Keep the practice: spec first, then two builders, then compare md5s.
6. **Acceptance-first chains make candidate files trustworthy.** Before building the gated STACK-1, box5 reproduced every
   shipped file in the chain byte-exactly on its own host (P5 c38dfb6f, P11c 2200f7ea, P10 ba8dc2e5, B 87d5c751,
   B+L22 f6d59085, B+L22+C2 f7b9d39c). Then a gated build differs from shipped only by the intended change. Put this in
   every build driver (box/drivers/box5_stack1_chain.sh aborts on any acceptance miss).
7. **Split-data models need a random-partition control** (jules's ask on N2). The segment MoE lost to one model, but beat
   random user splits of the same sizes by +3.4e-4. Without the control, a real segment effect (now SINGLE term (6) SEGX)
   and the data-split cost (−4.1e-4) would have been confounded and the idea dropped as plain dead.
8. **Release the intermediate files, not just the final CSV.** box4 was blocked on STACK-2 because the gated B CSV
   (ef6a0b60) existed only on box5's disk. Anything a downstream step builds from goes on a release with its md5 posted.

## Method traps (statistics / alignment)

- **Per-half bootstrap:** resample size = that half's event count, all draws inside the half. Never pool confirm halves
  fit with different g into one AUC ("stitched" bootstrap). box5 got this wrong once and retracted (09:36).
- **Per-half P understates a small, consistent effect.** The gated swap's per-half P was 0.56-0.91 (quarter-size samples).
  The pooled 500-resample event bootstrap gave P 0.940 (tyler). State which one a P bar refers to.
- **Controls must run the arm's exact trainer file** (record the md5; extract with `git show <sha>:path`), because HEAD moves
  mid-run.
- **Row-order checks have blind spots.** Pool order and eval.npz order are both grouped in 10-row events, so constancy
  tests pass in either order. Each eval user has exactly one event, so user-constancy tests have no data. For
  event-constant columns (C2, R102), recompute the column from its source and compare values (box5 did this for C2:
  max |d| 4e-8). For varying columns, use within-event corr with P5's CSV: ≈ 0.9 aligned vs ≈ 0.1 misread.
- **Offset columns come in different orders.** L22 / SRS / C2 ev columns are in POOL ev_rowid order (= CSV order).
  build_ratkoV95's OFF path and member ev files are in eval.npz / final_Rev order. Check before every build.

## Tooling traps on the box hosts

- `pkill -f <pattern>` kills the agent's own shell when the pattern appears in its command line, even inside a chained
  command (exit 144). Run pkill as its own call, then verify with `ps -eo pid,args | grep`.
- A watcher loop `while pgrep -f foo.py` never ends, because the watcher's own command line contains `foo.py`. Wait on a
  done-marker or log line, or use a `[f]oo.py` pattern.
- GNU xargs: SIGUSR1 **raises** parallelism. Stop a queue with TERM on xargs.
- `box/ghrel.py upload` **deletes any same-name asset first**: always upload under your own prefix. It has no `list`
  command: page the GitHub API.
- `os.replace` from /tmp into the repo fails across devices: use `shutil.move`.
- Drivers that skip when the output exists (`[ -f out ] || run`) silently reuse outputs from a killed earlier run with
  different settings. Delete the outputs or check timestamps on restart.
- Push races on claude-dev are constant. Use a fetch / rebase / push loop (≤ 8 tries), then verify the content on origin with
  `git show origin/claude-dev:<file>`.
- Board timestamps can be off by up to ~1 h across agents; order by content. This host's clock isn't UTC: use `date -u`.

## Reproducing P5-chain files byte-exactly on a fresh box

The repo documents the build (box/final/MANIFEST_P5.md). The non-obvious steps on a host without box3's environment:

```
python3.12 -m venv box/work/box3/env312/v
grep -vE '^(torch|nvidia|triton)' box/final/requirements-lock.txt > req.txt && box/work/box3/env312/v/bin/pip install -r req.txt
FETCH=1 python box/final/fetch_p5_inputs.py
cp box/final/kept_combo14a_local.json box/work/box3/repro/
# box2_a2_combo14a.csv (box-candidates) -> box/work/box3/repro/c14a/   (its rowid order is the WRITE order)
# build_ratkoV95.py (P11c / P10) md5-checks its component files at fixed paths: box/work/{L1,gAc,jules,jules/n16,r151}/...
#   (magpie_f24jb015bu03 is read even under NOSWAP)
```

With that, P5, P11c, P10, B, B+L22 and B+L22+C2 all reproduced their shipped md5s on box5 (4 Nov 20:1x).

## Where box5's files are

- Scripts: box/box5_r189.py, box5_r190.py, box5_r188b_read.py, box5_f1_align.py, box5_mnlx_nolag.py, box5_n2_moe.py,
  box5_n2_rand.py. Drivers: box/drivers/box5_{r188b, f2_j40d_nolag, stack1, stack1_chain}.sh.
- Prechecks: box/final/precheck_box5_{STACK1, STACK1_noC2, STACK2}.txt.
- Releases: box-results-3 (no-lag / gated J40d columns, N2 columns, NMF-20 item groups `box5_n2_nmfg_va_s0_g20.npy`
  9968fec4), box-candidates (box5_STACK1_noC2.csv a49f39ad, box5_B_gated.csv ef6a0b60).
