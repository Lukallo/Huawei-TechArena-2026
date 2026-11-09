# Phase 1 branch archive

On 2026-11-09 the old Phase 1 branches were removed so the branch list only shows live work.
This folder keeps every note (`.md`, `.txt`, `.tsv`) that existed only on those branches, as a record of what was tried.
Each branch's full history, code included, stays in `main`: the commit "Archive merge: keep the history of the old
Phase 1 branches" has every branch tip as a parent, without changing any files. To look at a branch as it was, take its
tip from that commit's parent list:

```bash
git log -1 --format=%P --grep='^Archive merge' main | tr ' ' '\n'
git checkout <sha>
```

The counted Phase 1 result, its recipe and the debrief are under `phase1/box/` (`phase1/box/final/MANIFEST_B_L22.md`, `phase1/box/board_scores.tsv`, `phase1/box/DEBRIEF_2026-11-04.md`).

| Branch | Last commit | Unique commits | Notes kept | Last message |
|---|---|---|---|---|
| `loop-magpie` (loop-magpie/) | 2026-11-04 Luka Cvetkovic | 306 | 66 | R173 eval branch count |
| `loop-wolf` (loop-wolf/) | 2026-11-04 Claude | 230 | 40 | wolf: stand down, loop closed |
| `loop-feinmaster` (loop-feinmaster/) | 2026-11-05 Claude | 182 | 35 | loop-feinmaster: orchestrator checkpoint 0: ORCHESTRATOR.md, Assumptions, cycle  |
| `claude/keen-shannon-oh5f7e` (claude_keen-shannon-oh5f7e/) | 2026-11-02 Claude | 133 | 32 | loop-feinmaster: portable paths and RAM cap for local runs |
| `claude/zen-mayer-js9hxo` (claude_zen-mayer-js9hxo/) | 2026-11-02 Claude | 132 | 32 | loop-feinmaster: force-add run logs (gate/driver evidence) before archive |
| `lever-r4-marsellus` (lever-r4-marsellus/) | 2026-11-04 Claude | 124 | 43 | Lever R4: slate co-exposure item groups, dead |
| `adarsh-p-p-pushed-that` (adarsh-p-p-pushed-that/) | 2026-11-04 AdarshArunEire | 122 | 42 | R8 end-of-day: all round files |
| `loop-wasabi` (loop-wasabi/) | 2026-11-02 Shaurya Kapoor | 104 | 31 | loop-wasabi: W3 (Q17) done on box: exposure gain flat day 4 -> day 6 (+0.00178 - |
| `loop-fableA` (loop-fableA/) | 2026-11-04 Claude | 40 | 2 | fableA: evening record 2026-11-04 |
| `loop-butch` (loop-butch/) | 2026-11-04 Claude | 35 | 4 | FREEZE_NOTES: last check, STACK-2 not on board; B+L22 stays counted |
| `loop-vincent` (loop-vincent/) | 2026-11-04 Claude | 31 | 1 | vincent: R176 segment-wise blend weights harness |
| `loop-oldboy` (loop-oldboy/) | 2026-11-04 Claude | 30 | 14 | 올드보이: 저녁 검증 종료 기록(철수) |
| `loop-hattori` (loop-hattori/) | 2026-11-04 Claude | 29 | 11 | 服部:CLAUDE.md の先頭に言語規則(違反不可、日本語のみ)の節 |
| `loop-fableB` (loop-fableB/) | 2026-11-04 Claude | 28 | 1 | marla: evening record and close |
| `loop-jules` (loop-jules/) | 2026-11-04 Claude | 26 | 0 | jules: N2 review scripts + outputs |
| `loop-mia` (loop-mia/) | 2026-11-04 Claude | 21 | 5 | mia: R168 red-team test builder: scored-period (transductive) item exposure colu |
| `loop-lee` (loop-lee/) | 2026-11-04 Claude | 19 | 3 | 李:CLAUDE.md 顶部加入语言规则(所有输出只用中文,违反一次即 |
| `loop-raymond` (loop-raymond/) | 2026-11-04 Claude | 17 | 1 | raymond: final note at stand-down |
| `loop-angel` (loop-angel/) | 2026-11-04 Claude | 9 | 1 | angel M1 later-cut offset-scale cross-fit on d6 (+ fitted params json) |
| `loop-walker` (loop-walker/) | 2026-11-04 Claude | 2 | 1 | walker: lane 2, transfer decomposition by direction and user activity |
| `raymond-assets` (raymond-assets/) | 2026-11-04 raymond | 2 | 1 | fix MD5S.txt |
| `tyler-assets` (tyler-assets/) | 2026-11-04 Claude | 2 | 1 | tyler-assets: B+L22+C2+LSE(-0.010) probe |
| `claude/pensive-turing-2kd3oq` (claude_pensive-turing-2kd3oq/) | 2026-10-25 Claude | 1 | 1 | Add reframe plan: list load-bearing assumptions and kill tests after the board m |
