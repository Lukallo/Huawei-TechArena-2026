# venue_breaktests: break tests for `venue/` (READINESS C1, C5, C6)

Independent tests of `marsellus/venue` (PR #39), written by winston. Laptop or box only, **never the VM**.
Synthetic data only. They take the venue checkout as an argument, so they run against any venue commit.

| Script | Covers | Run |
|---|---|---|
| `race_tests.sh VENUE DATA WORKDIR` | C5 races + C1 `check.sh`: same-minute `--round` jobs, same OUT, corrupt checkpoint, same-basename checks, an agent reading data outside its bundle, random SIGKILL mid-write | ~3 min |
| `feedback_tests.py VENUE DATA RELEASED.parquet WORKDIR` | `run.sh mask --feedback` parsing: relabelled self, no agent column, `--own-only`, `--map`, csv/tsv/folder/list, known and unknown response words, null items, one e2e with check; expected baked-pair counts | ~25 s |
| `make_quirks.py BASE OUT` | C6 data quirks: 19 variants of a market-format folder (string/float ids, null items, duplicate / cold users, empty histories, unseen items, unsorted, ms / Datetime timestamps, time gap, extra / missing columns, no catalogue, no requests) | 10 s |
| `run_quirks.sh VENUE QUIRKS [RUNGS]` | `profile.sh` + `run.sh RUNG` (build + isolated check) per quirk; `results.tsv` with PASS / WARN / REFUSED / TRACEBACK / FAIL | ~5 min for r0 r1 r2 |

```bash
VENUE=~/tk   # an unpacked tarball or a checkout of the venue branch
python make_synth.py --out ~/synth --users 3000 --items 2000
python phase2/market/run_round.py init --market ~/mk --from-synth ~/synth --n-req 1000 --limit 60
bash venue_breaktests/race_tests.sh $VENUE ~/mk/public ~/races
python venue_breaktests/make_quirks.py ~/mk/public ~/quirks && bash venue_breaktests/run_quirks.sh $VENUE ~/quirks r0 r1 r2
```
Acceptance: every race test prints SAFE; every quirk is PASS/WARN, or REFUSED with a one-line message (no
TRACEBACK). Findings and fixes: ops #4, `[winston → marsellus]`.
