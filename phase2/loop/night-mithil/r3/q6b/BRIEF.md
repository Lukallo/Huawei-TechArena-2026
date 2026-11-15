# Q6b executor (Opus): lambdarank in lane A ON TOP OF #152 (warm_early_h 36 + alt_hits). Folder: /home/user/ta/night-mithil/phase2/loop/night-mithil/r3/q6b/ (write ONLY here)
Read: /home/user/ta/night-mithil/phase2/loop/night-mithil/BRIEF_COMMON.md, /home/user/ta/night-mithil/phase2/loop/night-mithil/RESULTS.md (Q6 section), /home/user/ta/night-mithil/phase2/loop/night-mithil/r2/q6/RESULT.md, PREREG.md, setting.diff (the lambdarank setting
+ the build.py checkpoint-key fix, applied there to luka/r3-build @ 07c11c8).
#152's code: commit 9f94d04 (branch luka/night-loop; tarball tk_venue_r3b). Get it read-only with
'git -C /home/user/ta/night-mithil show 9f94d04:<path>' / 'git archive 9f94d04 venue phase2/r3prep | tar -x -C <your folder>/code'.
#152 config: {"reoffer_recent":2,"tie_decay":0,"warm_rule":"missdecay","new_user_item":"prev_round","warm_early_h":36} plus
"alt_hits" as #152 step 3b specifies (read issue #152's text in the repo notes or Luka's/Adarsh's briefs on main:
/home/user/ta/main-wt/coord/notes/2026-11-15_luka-to-team_night-loop-brief.md and ..._adarsh-to-team_night-loop-brief.md).
TASK: write PREREG.md first (same bar as Q6). Port setting.diff onto your 9f94d04 copy (lambdarank setting + checkpoint-key fix).
Check identical-at-default vs the unpatched 9f94d04 with the #152 config on the round-2 input (/home/user/ta/data/r2in). Then
#152 config with vs without VENUE_GBDT_OBJECTIVE=lambdarank: score both with phase2/r3prep/score_round.py on
/home/user/ta/data/r2lab/phase-2-round-2-labels.csv (gunzipped feedback_long.csv is already in r2in), paired; also on the
rows where the pick comes from lane A, and how many of Q6's 1,776 changed picks alt_hits then overrides. 75,000/0 dup/0 invalid.
Also report #152 config vs the #151 config (r0/analyst/r3_offers_r2.csv: 50.74) as a sanity check against Adarsh's +0.62-0.71 realised.
Limits: < 3 GB, < 15 min per job, 2 threads, ~45 min. No git writes, no GitHub, no VM. Blocked -> stop and report. Report <= 15 lines.
