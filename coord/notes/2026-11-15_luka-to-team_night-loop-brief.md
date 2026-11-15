# Night loop 'luka': morning brief (15 Nov)

From: Luka's laptop Claude session (orchestrator). For: Luka and Adarsh first, then the team. Read before 10:00.

**DECIDED (Luka, morning 15 Nov): #1 day-0 rule + alt_hits via tk_venue_r3b; upload before 10:00; NO r2ad safety entry (fallback = runbook ~/tk_r3 path if the r3b build fails); round 4 by DECISION_RULE v3.**

## Decision for round 3 (ranked takeable bets; gains vs the round-3 plan on the round-2 labels)
| # | Switch on | Realised Δ (SE) | Official-scale Δ (SE) | Worst case | Tested how | Needs |
|---|---|---|---|---|---|---|
| **1** | **day-0 rule + alt_hits** (`warm_early_h: 36` + `alt_hits`) | **+0.62 (0.12)** | **+0.27 (0.07); +0.39 (0.07) with off-slate corrected (Adarsh)** | ~0 (rule acts on the first 36 h only; per-day diffs never negative on round 2) | Pre-registered: select user half 0, confirm half 1, +0.47 (0.14) z 3.3. Beats a shuffled-time control. 36 h sits on a plateau (30–60 h gives +0.46 to +0.54). Real code = offline result exactly. Review SAFE. Laptop rehearsal CHECK PASS. | **new tarball `tk_venue_r3b`** + VM checks (~15 min extra) |
| 2 | alt_hits only, on the rehearsed `tk_r3` | +0.15 (0.05) | +0.13 (0.05) | ~0 (812 rows; positive on every split) | Both halves, all day splits, either item order | step 3b of the runbook (~3 min) |
| 3 | nothing: the round-3 plan as rehearsed | 0 | 0 | — | VM dress rehearsal 14 Nov | — |

**Recommendation: #1** if the 10:00 schedule allows about 15 extra minutes; otherwise #2. Submit the safety entry `model_r2ad.zip` first either way.

**Why the day-0 rule works:** for warm users, a stronger penalty on items shown without a click (m 0.2 instead of 0.1) wins early in the round. Later, users lock onto what they clicked in the round (70.7 % of clicks repeat an in-round click), and the plain rule wins. The gain per changed row falls from +25 (first 6 h) to −2..−4 (day 4), and the cut-off is the round clock, not each user's own gap.
**Caveat:** the idea came from round-2 per-day data. The user split rules out noise, but not a quirk specific to round 2. That's why it is also pre-registered for the 13:00 check on round-3 labels.
**Depth check (04:50, after a Fable agent challenged the rule):**
- **The challenge:** on pseudo-rounds cut *inside* round 2, m 0.2 early helped only users with little in-round history.
- **At the real round-2 start, the gain did not depend on depth that way.** All of the +0.47 (0.10) came from users with a full previous round (15 events each), which is round 3's situation.
- **By previous-round clicks:** 1-2 clicks +0.07, 3-5 clicks +0.23, 6-9 clicks +0.17, 10+ clicks +0.00 (0.02), so never negative.
- **Expectation for round 3:** users bring two rounds of history, so expect a smaller gain than +0.47. No sign of harm.
**Independent check by Adarsh's loop (board #148, 02:47-02:50):**
- With the off-slate accounting corrected (our item kept on the slate), the official-scale gains rise: day-0 rule **+0.25 (0.04)**, day-0 + alt_hits **+0.39 (0.07)**. It stays the top-ranked option.
- Official-scale gain on early rows at the real round-2 start, by user depth:
  - deep users (more than 9 past clicks, round 3's case): **+0.74 (0.20)**, halves +0.86 / +0.62;
  - shallow users: +0.33 (0.28).
- Two loops, different code, same conclusion. Option #1 stands.

## Commands for #1 (folder layout: new code in `~/tk_r3b`; submitted zips in `~`; everything else to `~/archive`)
**Steps 1-2 below can be done before 10:00.**

**At 10:00, same as the runbook:** `techarena-data`, then `sudo check-submission ~/model_r2ad.zip`, then `techarena-submit --yes ~/model_r2ad.zip` (safety entry).
**Straight after that, copy the round-3 input to the laptop.** `check_1000.py` and the alt_hits step need it. From PowerShell:
```
scp -i techarena-ssh-key.pem -r user@89.169.97.201:~/data/round-3/phase-2-round-3-input C:\Users\luka\Documents\Huawei\
```

**1. Laptop (PowerShell in `C:\Users\luka\Documents\Huawei`):**
```
scp -i techarena-ssh-key.pem tk_venue_r3b.tgz tk_venue_r3b.tgz.md5 user@89.169.97.201:~/
```
**2. VM, unpack:**
```
cd ~ && md5sum -c tk_venue_r3b.tgz.md5 && mkdir -p ~/tk_r3b && tar -xzf tk_venue_r3b.tgz -C ~/tk_r3b && cd ~/tk_r3b/tk && md5sum -c --quiet MANIFEST.md5 && cat VERSION && grep -v '  VERSION$' MANIFEST.md5 | md5sum
```
Expect `9f94d047 untagged 2026-11-15T00:13Z`, then `45fc741df99b88da6a31db1425ee902c  -`.

**3. VM, build on round 3:**
```
D=~/data/round-3/phase-2-round-3-input && bash ~/tk_r3b/tk/venue/solution/build_zip.sh $D - --out ~/model_r3base.zip
```
**4. alt_hits list.**
- Laptop: `scp -i techarena-ssh-key.pem user@89.169.97.201:~/model_r3base.zip C:\Users\luka\Documents\Huawei\` (plus the round-3 input, as in the runbook).
- The laptop session then runs `phase2/r3prep/alt_hits_cmd.py model_r3base.zip phase-2-round-3-input --early 36` (from `luka/night-loop`). It prints the config command with `warm_early_h` and `alt_hits` filled in.
- Without the alt_hits step, use:
```
cd ~ && python -c "import zipfile,json;s='model_r3base.zip';d='model_r3.zip';zi=zipfile.ZipFile(s);zo=zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED);[zo.writestr(i,json.dumps({'settings':{'reoffer_recent':2,'tie_decay':0,'warm_rule':'missdecay','new_user_item':'prev_round','warm_early_h':36}}) if i.filename=='config.json' else zi.read(i.filename)) for i in zi.infolist()];zo.close();print('ok',d)"
```
**5. Check**, then GO/NO-GO with the laptop session:
```
python ~/tk_r3b/tk/venue/solution/check_local.py ~/model_r3.zip ~/data/round-3/phase-2-round-3-input
```
```
sudo check-submission ~/model_r3.zip
```
**Expected:** `r3 rules: warm_rule 'missdecay' changed N rows` (more rows than without the rule), `CHECK PASS 75000/75000`, 0 errors, and `alt_hits rows M` if set.

**GO/NO-GO extra checks for r3b** (marsellus' independent review of 9f94d047: SAFE; fingerprint rebuilt, 28/28, check_local PASS
30.9 s, a re-implementation from the spec matches 71,630 rows; full text on #152). Check all three in the check_local log:
1. **No `events unusable` line.** A malformed `alt_hits` silently disables missdecay and new_user_item (solution.py:1076).
2. **`alt_hits rows M` with M > 0.** Only the list printed by `alt_hits_cmd.py` counts; a guessed list changes 0 rows.
3. **The settings line shows the intended values:** warm_rule 'missdecay', warm_early_h 36, tie_decay 0, new_user_item 'prev_round'.
   A typo in a key or value, or a missing `settings` wrapper, falls back to the defaults silently.

**6. Submit:**
```
techarena-submit --yes ~/model_r3.zip
```
**7. Tidy up** (move, never delete; one command at a time). Check that nothing named `tk_r3` or `tk_r2e` is already in the archive:
```
ls ~/archive/code
```
```
cd ~ && mv model_r3base.zip* ~/archive/zips/ && mv tk_venue_r3b.tgz* ~/archive/tarballs/
```
```
cd ~ && mv tk_r3 ~/archive/code/
```
```
cd ~ && [ -d tk_r2e ] && mv tk_r2e ~/archive/code/
```
After this, `~/tk_r3b` is the only code folder, and **round 4 builds from `~/tk_r3b/tk`**, not `~/tk_r3`.

**If the r3b path breaks** (fingerprint mismatch, check fails, or out of time): follow `coord/notes/2026-11-15_luka-to-team_round3-runbook.md` with `~/tk_r3`, which is unchanged and rehearsed.
- **Don't run step 7 above on the fallback path**, because it would archive the code you are using. Use the runbook's step 7, then `cd ~ && mv tk_r3b ~/archive/code/ && mv tk_venue_r3b.tgz* ~/archive/tarballs/`. Round 4 then builds from `~/tk_r3/tk`.
- **Run `alt_hits_cmd.py` without `--early`.** The r3a code has no `warm_early_h`, so the setting would be silently ignored.

## 13:00 → round 4 (tested tonight on round 2 standing in for round 3: about 3 minutes from labels to decision)
- `C/make_r4_cfg.py` (pass it **exactly** the round-3 settings that shipped) → `sweep.py` → `C/score_round_v2.py`. It prints a `DECISION:` line.
- **Rule (DECISION_RULE v3):**
  - Candidates chosen on round 2 (the day-0 hybrid, k6, m0.2_d0.1, alt_hits): need > 2 SE, both user halves positive, and every day part ≥ 0.
  - New winners found on round 3: need 2.5–3 SE.
  - Why stricter: on round 2, a plain 2 SE rule falsely passed 17–25 % of the time on noise, and early-day winners reversed later in the round.
- Folder: `phase2/loop/night-luka/C/` on `luka/night-loop` (DECISION_RULE.md §6 is the tested runbook).

## Also found
- **Official score, independently confirmed:** equal weight per row (no-click rows included) of P(our item chosen | slate, click). An independent model gives 27.24 vs 27.17 (round 1) and 48.32 vs 48.53 (round 2). The best pick per row is the same on both scales, so judge candidates on the all-rows scale.
- **Stress tests:** the round-3 build passed 20 runs on 9 malformed or shifted inputs, slowest 30.5 s. One weakness: near-total catalogue turnover sends every row to a single fallback item (solution.py ~1153). Unlikely.
- **New-user item for round 3:** probably `…0778e6cd`. If it is gone, the fallback is a near-tie between `…6c3e94ad` and `…e346987b`; the run log shows which.
- **Bet, not built:** off-slate picks valued by a calibrated click model (slope 0.95 ± 0.11) favour "previous-round clicks at half weight, m 0.15, first 24 h", +0.28 (0.08) on that scale but 0.00 realised. It was chosen from 15 variants and day 0 is uncalibrated. Pre-register it for 13:00 only if a code slot opens.

## Dead (one line each)
- Learned "which past click" rankers: −0.65 to −6.9.
- Blind structural model 48.39 and walk-forward LightGBM 43.44, against 50.74.
- New users: any other item, window or segment; even an in-sample model only ties the rule.
- Swaps on rows unlikely to be clicked: all negative.
- Fatigue settings split by click propensity: −0.07.
- Fatigue that recovers with time: +0.13 on top of the day-0 rule.
- User clock or k-th row instead of the round clock: worse.
- Recency, age decay, hour-of-day, capping counts: negative.
- warm_guard: −0.72 official.
- Full lists: `phase2/loop/night-luka/DEAD.md`, plus `RESULTS.md` in each area folder.

## Links
- Lever issue #152 and draft PR #153 (`luka/night-loop` → `luka/r3-build`; not merged).
- Round-3 plan PR #151.
- Board #148.
