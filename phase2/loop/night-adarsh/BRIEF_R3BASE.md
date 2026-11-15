# NEW BASE (02:30 UTC Sun) — overrides BRIEF_COMMON's policy and anchor sections. Everything else in BRIEF_COMMON still binds.

Round-2 labels landed at 22:15. On them the old GO config (mode 4 rival) LOST: ours 26.2 vs mode 2 39.1 on 1,282 differing slates (-12.9 +- 3.8). The team's round-3 config is now Luka's PR #151:
  {"settings": {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}}
Replay on round 2 vs our submission r2ad (realised 42.40; official 48.53): mode 2 42.87; + new_user_item 46.53; + missdecay 50.74 (official-scale +6.20 +- 0.33); ratio a0 b6 51.21 (+6.33, a tie).
Candidate add-ons: `warm_early_h` 36 (PR #153, luka/night-loop: rows in the first 36 h use missdecay m=0.2): +0.47 +- 0.11 realised / +0.14 +- 0.04 official; with alt_hits +0.62 / +0.27.
Score scale: judge everything on the OFFICIAL (all-rows) scale = equal weight per row of P(our item chosen | slate, click); also report realised.
Decision rule for new winners: 2.5-3 SE (2 SE passes 17-25 % on noise, per Luka's loop).

## Paths
- Round-2 labels: C:/ta/data/r2lab/phase-2-round-2-labels.csv.gz (history events mixed in: cut to the round window from C:/ta/data/r2in/round_config.json).
- Round-2 input: C:/ta/data/r2in/. Our round-2 submitted offers: C:/ta/data/r2ours/r2_ours_submitted_model_r2ad.csv (THE final one).
- PR #151 build (read-only copy): C:/ta/r3build/ (venue/solution/solution.py has `_r3_rules`; replay kit C:/ta/r3build/phase2/r3prep/: score_round.py, sweep.py, r4_configs.py, README.md).
- PR #153 (warm_early_h) solution: C:/ta/r3early/venue/solution/.
- Other loops' dead lists (read them; don't repeat): phase2/loop/night-luka/DEAD.md on origin/luka/night-loop, phase2/loop/night-anish/RESULTS.md on origin/anish/night-loop (read with `git -C C:/ta/night-adarsh show origin/<branch>:<path>`; reading is not a git write).
