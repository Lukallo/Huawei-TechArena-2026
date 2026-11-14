# Round 0 analyst brief (Opus). Folder: /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/analyst/ (write ONLY here)
Read first: /home/user/ta/night-mithil/phase2/loop/night-mithil/BRIEF_COMMON.md (situation, yardsticks, data, bars, hard rules) and /home/user/ta/night-mithil/phase2/loop/night-mithil/DEAD.md.
Objective: make this loop's yardsticks trustworthy, then map where the round-3 policy loses points.
1. HARNESS: copy /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/harness/* into your folder; replace every hard-coded path (Anish's /tmp/... scratchpad, Luka's C:/...)
   with /home/user/ta/data/... (r1in, r1lab, r2in) and your folder; build ev.pkl (build_ev.py). Venue code to import:
   /home/user/ta/night-mithil/venue/solution/ (bestresp.py) -- read only, copy if a script needs to patch it.
2. ANCHOR (round-1 emulation): emu_r3.py 4 3 must reproduce the anchor EXACTLY: T=4 93.06 / 57.69 / LB 53.69 on 6,065 rows;
   T=3 92.70 / 55.75 / 51.68 on 12,121. If off by > 0.2, stop and report why (do not continue to step 4).
3. ROUND-2 REPLAY: reproduce Luka's replay of the round-3 config on the round-2 labels with
   /home/user/ta/night-mithil/phase2/r3prep/score_round.py (read it first): r2ad (submitted) realised 42.40;
   round-3 config {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"} realised 50.74
   (+6.20 +- 0.33 official scale). To get the round-3 picks for round 2 you must run the solution on the round-2 INPUT
   (/home/user/ta/data/r2in) with that config: see phase2/r3prep/ (zip_with_config.py, README/notes) and
   venue/solution/build_zip.sh + check_local.py in the worktree; build into your folder or /tmp, never into the worktree.
   Save the offer file (rowid,itemID) in your folder. Report your numbers next to Luka's.
4. ERROR MAP for the round-3 config on the round-2 labels (exact replay, our pick on the slate or not): points lost per
   segment = rows x (ceiling - ours) on the 0-100 scale, with the ceiling defined as in /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/harness/errmap.py (say which).
   Segments at least: warm clear favourite; warm tied top counts; warm 1-click users; history but no valid past click
   (lane A rows); cold/new users; rows late in the round (day 4-5); items near valid_to; rows where rivals agree vs disagree;
   off-slate picks. Also the in-round share: how much of the loss is on rows whose user clicked something earlier IN the
   round (unknown to us at serving time).
Output: /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/analyst/ERRORMAP.md (table sorted by points lost, with row counts and SEs) + ANCHOR.md (both yardsticks,
your numbers vs the targets). Report <= 15 lines.
