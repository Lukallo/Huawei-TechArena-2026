# Round 3 runbook (Sun 15 Nov, round 10:00–13:00)

From: Luka (written by his laptop Claude session), 14 Nov ~23:45. For: the team, and Adarsh in particular.

**Act:** read before 10:00. Luka types every VM command; agents never touch the VM.

## Proposed round-3 config: Luka/Adarsh decide at 10:00
Round 3 uses PR #151 (`luka/r3-build` @ b572462c). It is already unpacked on the VM in `~/tk_r3` (tarball `tk_venue_r3a`,
fingerprint `7fcd4610849db2444d02f51c717d0015`), and it passed a VM dress rehearsal tonight (CHECK PASS 25 s, check-submission OK).
```
{"settings": {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}}
```

**Replay on round 2, against our round-2 submission r2ad** (exact: our picks scored on the labelled pooled slates):

| config | realised | official-scale Δ |
|---|---|---|
| r2ad (submitted, official 48.53) | 42.40 | – |
| mode 4 rival, i.e. the 18:52 GO config (≈ r2ad) | ≈ 42.4 | ≈ 0 |
| mode 2 | 42.87 | +0.37 ± 0.10 |
| + `new_user_item` (#149) | 46.53 | +3.16 ± 0.27 |
| **+ warm `missdecay` (proposed)** | **50.74** | **+6.20 ± 0.33** |
| + warm `ratio` a0 b6 (#150), equal alternative | 51.21 | +6.33 ± 0.35 |

**This replaces the 18:52 GO config** (mode 4 rival, `coord/notes/2026-11-14_adarsh-to-luka_round3-blend.md`). That config was written
before the round-2 labels arrived. On those labels, mode 2 beats rival, and the two rules add +8.3 more.

**Alternative:** the k6 config is `"warm_rule":"ratio","warm_a":0,"warm_b":6`. It is the same code and a statistical tie.

## Timeline
| when | who | what |
|---|---|---|
| 10:00 | Luka (VM) | get the round-3 data; submit `model_r2ad.zip` as a safety entry so the round can't score 0 |
| 10:05 | Luka (laptop) | copy the round-3 input to the laptop |
| 10:10 | laptop Claude | `check_1000.py`: schema, new-user share, and the new-user item valid in round 3 |
| 10:15 | Luka (VM) | build, set the config, check_local, check-submission |
| ~10:30 | Luka + laptop | GO/NO-GO: CHECK PASS, check-submission OK, no `!!`, the `r3 rules:` log line present |
| ~10:35 | Luka (VM) | `techarena-submit --yes ~/model_r3.zip` |
| after | Luka (VM) | tidy up (below) |

## VM commands (one per block; folder layout: `~/tk_r3` = code, submitted zips in `~`, everything else in `~/archive`)
**0. Data.** As in rounds 1–2: `techarena-data`. The input should then be at `~/data/round-3/phase-2-round-3-input`. Check with:
```
ls ~/data/round-3/phase-2-round-3-input
```

**1. Safety entry** (the round-2 zip runs fine on new data; its bestresp falls back to mode 2 by design):
```
sudo check-submission ~/model_r2ad.zip
```
```
techarena-submit --yes ~/model_r2ad.zip
```

**2. Laptop (PowerShell, in `C:\Users\luka\Documents\Huawei`):**
```
scp -i techarena-ssh-key.pem -r user@89.169.97.201:~/data/round-3/phase-2-round-3-input C:\Users\luka\Documents\Huawei\
```

**3. Build** (the model trains in the scoring environment):
```
D=~/data/round-3/phase-2-round-3-input && bash ~/tk_r3/tk/venue/solution/build_zip.sh $D - --out ~/model_r3base.zip
```

**3b. Optional `alt_hits` (+0.15 ± 0.05 on round 2, both halves positive; costs about 3 minutes).** Copy the build to the laptop.
From PowerShell in `C:\Users\luka\Documents\Huawei`:
```
scp -i techarena-ssh-key.pem user@89.169.97.201:~/model_r3base.zip C:\Users\luka\Documents\Huawei\
```
The laptop session then runs `phase2/r3prep/alt_hits_cmd.py model_r3base.zip phase-2-round-3-input` (30 s). It prints a
step-4 command with `alt_hits` filled in, or "NOT OK", in which case use the plain step 4 below.
What it does: known users whose past clicks have all expired get one of two popular items. If they've already seen it, they
get the other one instead. On round 2, the unseen one won 30 % against 7 % for the one already seen.

**4. Set the config** (plain version; use the printed `alt_hits` version instead if step 3b gave one):
```
cd ~ && python -c "import zipfile,json;s='model_r3base.zip';d='model_r3.zip';zi=zipfile.ZipFile(s);zo=zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED);[zo.writestr(i,json.dumps({'settings':{'reoffer_recent':2,'tie_decay':0,'warm_rule':'missdecay','new_user_item':'prev_round'}}) if i.filename=='config.json' else zi.read(i.filename)) for i in zi.infolist()];zo.close();print('ok',d)"
```

**5. Check** (both outputs go to the laptop session):
```
python ~/tk_r3/tk/venue/solution/check_local.py ~/model_r3.zip ~/data/round-3/phase-2-round-3-input
```
```
sudo check-submission ~/model_r3.zip
```
**Expected:** `r3 rules: warm_rule 'missdecay' changed N rows, new_user_item rows M`, `CHECK PASS 75000/75000`, every error count 0,
well under 240 s; check-submission `OK`.

**6. Submit** (after GO):
```
techarena-submit --yes ~/model_r3.zip
```

**7. Tidy up** (move, never delete). The unconfigured build goes to the archive; `tk_r2e` is superseded:
```
cd ~ && mv model_r3base.zip* ~/archive/zips/ && mv tk_r2e ~/archive/code/
```

## If something breaks
- **`!! r3 rules failed`** in the log: the rules are wrapped in try/except and the output falls back to plain mode 2, which is still
  valid. Paste the traceback to the laptop session. Mode 2 alone is still +0.4 over r2ad, so it is shippable.
- **check_local FAIL** (invalid or duplicate rows): don't submit. The safety entry stands. See `toolkit/CHEATSHEET.md` F1–F4 / D1–D6.
- **No round-3 data folder:** `ls ~/data`, then paste the output.

## Round 4 (14:00): the decision takes about 5 minutes once the round-3 labels are out
Kit on `luka/r3-build`, `phase2/r3prep/`. It was rehearsed tonight with round 2 standing in for round 3: 15 configs in 2 minutes.
1. **VM:** after scoring, `techarena-data` again. That gives `~/data/round-3/phase-2-round-3-labels.csv`.
2. **Laptop, PowerShell:**
   `scp -i techarena-ssh-key.pem user@89.169.97.201:~/data/round-3/phase-2-round-3-labels.csv C:\Users\luka\Documents\Huawei\`
3. **Laptop session:**
   - `r4_configs.py` writes the candidates: the submitted config, the missdecay grid, ratio k4/6/8/12, alt_hits in both orders,
     and ablations of each rule.
   - `sweep.py <model_r3base.zip> <round-3 input> <round-3 labels> OUT configs.json` replays and scores them all.
   - Score with `phase2/loop/night-luka/C/score_round_v2.py` (branch `luka/night-loop`). It adds day splits and a `--z` threshold.
4. **Decision rule** (night loop, area C: `C/DECISION_RULE.md`). On round 2, "2 SE + both halves" falsely passed 17 % of the
   time on noise, and the configs that won the early days lost the late days. Keep the round-3 config unless one of these holds:
   - **A candidate already chosen on round 2** (k6, m0.2_d0.1, alt_hits, or a combination) is > 2 SE on round 3, positive in
     both user halves AND positive in all four day parts (days 0-1, 2-4, 0-2, 3-4). Round 3 is an out-of-sample test of these.
   - **A new winner found on round 3** is > 2.5 SE (3 SE if the gain is < 0.3), passes the same split checks, and was not
     negative on round 2.
   Then rebuild on the round-4 input in the current code folder (`~/tk_r3b` if the night-loop brief path shipped in round 3, else `~/tk_r3`), set the config with the step-4 command, and run check_local,
   check-submission, GO, submit.
5. **Safety entry first,** as at 10:00: submit `~/model_r3.zip` the moment round 4 opens.
- Regenerate `own_prev` only if round 4 uses mode 4. Mode 2 and the rules don't need it.
