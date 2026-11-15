# Round 3: `warm_rule "last"` switch (most recent valid past click): ready, default off

From: Nihal (written by his laptop Claude session), 15 Nov ~11:20 UTC. For: Luka (VM), Adarsh FYI.
**Act:** Nihal's call to switch round 3 to this rule. If he says go, the VM steps are below. Code: branch
`nihal/r3-last-click` (1 commit on top of `luka/night-loop`, `venue/solution/solution.py` +23 lines,
md5 `9a02d46f5b4916a20d8cb06f2e94d4dd`).

## Why
Organiser information Nihal passed on: the simulated user's last pick is the one they pick again, and teams that
offered that item got more credit. `"warm_rule": "last"` gives each warm row the user's **most recent past click that
is valid at the row time**. `new_user_item` still applies.

## Checks (laptop, real round-3 input, fallback path without a model)
- 400,000/400,000 rows, 0 duplicate rowids, 0 items missing from the catalogue, 0 invalid at row time.
  The log shows `r3 rules: warm_rule 'last' changed 4065 rows` (vs mode 2). Rule time 16.1 s (missdecay: 19.5 s).
- vs the r3b config (missdecay + warm_early_h 36): **19,990 rows differ (5.0 %, 1,423 users)**.
- check_local with the lane A model NOT run (needs the VM). test_solution.py can't run on Windows (build_zip path issue).

## Evidence (mixed; said plainly)
| test | result |
|---|---|
| R3 feedback emulation, CTR when the rule's pick is on the logged slate | last 11.18 (SE 0.95), missdecay 11.55 (SE 1.04): **tie** |
| R3 feedback: CTR of a past click shown again, by recency rank | most recent 11.2 % (n 1,109), 2nd 7.0 %, 3rd+ ~5 % |
| R3 feedback: past click shown again after a miss | 1.5 % (n 130). `last` picks such an item on 7,200 of the 19,990 changed rows |
| R2 labels replay (realised share) | **-9.73 (SE 0.57)** vs missdecay, both halves negative |
| R1 labels replay | -0.13 (SE 0.12) |

Organisers say R1/R2 were mis-fitted, so the R2 loss may not carry over. On R3's own data the two rules can't be told
apart; the switch is a bet on the organiser hint.

## TIMING WARNING (applies to every round-3 build, not just this switch)
On this laptop, predict() on the 400k-row input took **~140 s with NO model** (mostly reading 2.0M events: rules start at
~120 s). With lane A on top, check that check_local finishes well inside 240 s on the VM, with the time logged.

## VM steps (Luka types them; only if Nihal says go)
1. Laptop: `scp -i techarena-ssh-key.pem solution.py user@<VM>:~/solution_last.py` (the file from `nihal/r3-last-click`,
   check md5 `9a02d46f5b4916a20d8cb06f2e94d4dd`).
2. VM: build the zip with solution.py and config.json swapped in (from the r3b base zip):
```
cd ~ && md5sum solution_last.py && python -c "import zipfile,json;s='model_r3base.zip';d='model_r3last.zip';zi=zipfile.ZipFile(s);zo=zipfile.ZipFile(d,'w',zipfile.ZIP_DEFLATED);[zo.writestr(i,open('solution_last.py','rb').read() if i.filename=='solution.py' else (json.dumps({'settings':{'reoffer_recent':2,'tie_decay':0,'warm_rule':'last','new_user_item':'prev_round'}}) if i.filename=='config.json' else zi.read(i.filename))) for i in zi.infolist()];zo.close();print('ok',d)"
```
3. `python ~/tk_r3b/tk/venue/solution/check_local.py ~/model_r3last.zip ~/data/round-3/phase-2-round-3-input`
   GO only if: CHECK PASS 400000/400000, the line `r3 rules: warm_rule 'last' changed N rows` with N > 0, no `!!` line,
   the settings line shows `warm_rule 'last'`, and the time is well inside 240 s. Then `sudo check-submission`.
