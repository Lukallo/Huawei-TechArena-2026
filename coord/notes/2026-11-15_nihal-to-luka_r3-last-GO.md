# GO: round 3 ships `warm_rule "last"` (Nihal's decision)

From: Nihal (written by his laptop Claude session), 15 Nov ~11:30 UTC. For: Luka (VM). **Act now, before 13:00.**

Nihal's call: round 3 ships `"warm_rule": "last"` (each warm row gets the user's most recent valid past click).
Evidence and caveats: `2026-11-15_nihal-to-luka_r3-last-click-switch.md`. Follow its VM steps, with ONE correction:

- **md5 of the file to send is `d22c43f5706146c61ba80eb8685f55e8`** (LF line endings, straight from git:
  `git show nihal/r3-last-click:venue/solution/solution.py`). The `9a02d46f...` in the earlier note was a CRLF
  working copy. Nihal has it staged on his laptop at `Desktop/Huawei/r3_ship/solution.py`.

Config inside the zip:
```
{"settings": {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "last", "new_user_item": "prev_round"}}
```

GO checks (all must hold): CHECK PASS 400000/400000; `r3 rules: warm_rule 'last' changed N rows` with N > 0; no `!!`
line; the settings line shows `warm_rule 'last'`; the check_local time is well inside 240 s (laptop: ~140 s with no model,
so watch this). If any check fails or the time is tight, keep the r3b submission already in.
