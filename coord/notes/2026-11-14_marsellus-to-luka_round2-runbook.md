# Round 2 runbook (15:30-19:00): copy-paste, in order

From: marsellus, 14 Nov 2026 14:00 UTC. For: Luka (VM operator). Code on the VM: **venue-v2.3** (main 6e6f6dd0),
fingerprint `aefbfb7a81fa065c5cc67e375b0c93e6`. Every command below runs on the VM (you type it), except where marked.
Rehearsed here on an 8-day synthetic history: default build 13 s, check_local CHECK PASS 29.8 s; cold_k 20 PASS 31.4 s;
VENUE_TRAIN_DAYS=99 PASS 34.1 s.

## 0. Before 15:30 (once)
```
cd ~/tk && cat VERSION && grep -v '  VERSION$' MANIFEST.md5 | md5sum     # 6e6f6dd0 venue-v2.3 / aefbfb7a...
source /opt/techarena/bin/activate-torch && export VENUE_PY=$(command -v python)
```

## 1. 15:30: round-1 labels off the VM (for the decisions)
```
ls -la ~/data/round-1/          # phase-2-round-1-labels.csv there? If not yet: techarena-data, then ls again
```
Laptop (PowerShell, in the repo clone): `scp phase2-vm:~/data/round-1/phase-2-round-1-labels.csv venue_data/round-1/`
and the submitted zip: `scp phase2-vm:~/model.zip venue_data/round-1/model_r1.zip`, then
`git add venue_data/round-1; git commit -m "round-1 labels"; git push` (or upload the CSV to marsellus).
marsellus then runs decide_r2.py / eval_regime.py and tells you which of the two switch lines in step 3 to use.

## 2. 16:00: round-2 data + a SAFE submission first (target 16:30)
```
techarena-data && N=2 && D=~/data/round-$N/phase-2-round-$N-input && ls -la $D && cat $D/round_config.json
cd $D && head -2 x_pred.csv && head -2 catalog.csv && head -1 feedback.jsonl | cut -c1-200 && wc -l x_pred.csv feedback.jsonl; cd ~/tk
bash ~/tk/venue/solution/build_zip.sh $D - --out ~/model_r2.zip
python ~/tk/venue/solution/check_local.py ~/model_r2.zip $D          # must end CHECK PASS 75000/75000-ish
sudo check-submission ~/model_r2.zip                                 # OK: ... same way + 120 of 120 rows
techarena-submit --yes ~/model_r2.zip
```
Paste marsellus the `prepare:` line, the `[offer] window regime:` line, and the CHECK line. Expect `regime: standard`.

## 3. Only the switches the labels confirmed, then resubmit (before 18:30)
- New users spread over top-20 (`cold_k`), if confirmed:
  `sed -i 's/"cold_k": 0,/"cold_k": 20,/' ~/tk/venue/solution/solution.py && grep -n '"cold_k"' ~/tk/venue/solution/solution.py`
- Round-1 training mode, only if the 8-day mode checked worse: put `VENUE_TRAIN_DAYS=99 ` in front of build_zip:
  `VENUE_TRAIN_DAYS=99 bash ~/tk/venue/solution/build_zip.sh $D - --out ~/model_r2b.zip`   (log shows `VENUE_TRAIN_DAYS=99`)
Then (without the env var if not needed):
```
bash ~/tk/venue/solution/build_zip.sh $D - --out ~/model_r2b.zip
python ~/tk/venue/solution/check_local.py ~/model_r2b.zip $D         # CHECK PASS, and the log shows "cold: top-20" if on
sudo check-submission ~/model_r2b.zip
techarena-submit --yes ~/model_r2b.zip
```
Undo the cold switch: `sed -i 's/"cold_k": 20,/"cold_k": 0,/' ~/tk/venue/solution/solution.py`.

## Rules
- Anything fails or looks odd: keep the step-2 submission (the last good upload counts) and paste the output.
- Freeze 30 min before the deadline. Copy `~/data/round-2/` off the VM after the round (venue_data/round-2/).

## Update 14:40 UTC: stay on venue-v2.3
Main has moved on since v2.3 (#74 row ordering, #92, #93 off-catalogue build stop). Main's defaults still give the same
picks, but #74 delays the first yielded batch from 2.7 s to 23.7 s (against the organisers' "yield as you compute" hint),
and #93 can stop the build if round 2's catalogue drops many items shown on 13 Jan (override `PREPARE_MAX_OFFCAT=1`).
**Keep venue-v2.3 on the VM for round 2.** If a switch the labels confirm needs new code, marsellus sends a bundle
built for that purpose; don't build one from main.
