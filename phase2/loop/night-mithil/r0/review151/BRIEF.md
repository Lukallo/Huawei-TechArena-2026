# Independent review of PR #151 (Fable reviewer; the code was written by Opus). Folder: /home/user/ta/night-mithil/phase2/loop/night-mithil/r0/review151/ (write ONLY here)
Read /home/user/ta/night-mithil/phase2/loop/night-mithil/BRIEF_COMMON.md (situation, hard rules). The PR: branch luka/r3-build @ 07c11c8, checked out READ-ONLY at
/home/user/ta/night-mithil (do not edit it; copy into your folder if you need to run modified code).
Diff to review: git -C /home/user/ta/night-mithil diff d664a8ca..07c11c8 -- venue/solution (solution.py: the _r3_rules /
warm_rule / new_user_item / warm_guard code; own_prev.json). Also read phase2/r3prep/ (score_round.py, zip_with_config.py, notes)
and Luka's runbook /home/user/Huawei-TechArena-2026/coord/notes/2026-11-15_luka-to-team_round3-runbook.md.
Find real defects that could cost points or a round: wrong ranking vs the documented rule (missdecay, ratio a/b), off-by-one
in "shows"/"misses", leakage of anything unknowable at x_pred time, validity-window handling (valid_from/valid_to, items
expiring mid-round), duplicate rowids, invalid items, crashes or slow paths (240 s incl. load), behaviour when the round-3
input differs (new users, catalogue churn, missing feedback file, feedback schema), new_user_item when the previous round's
winner is invalid in round 3, and whether the DEFAULT config (all switches off) picks identically to the base.
Run: venue/solution/test_solution.py from a copy in your folder (needs pyarrow; installed); a local check on the round-2 input
(/home/user/ta/data/r2in) with the proposed config: 75,000 rows, 0 dup, 0 invalid, wall time; picks at defaults vs the base
(d664a8ca) on the same input.
Report <= 15 lines: defects most severe first with file:line, how you saw each (command + output), then pass/fail of every
check, then what you could not check. Write REVIEW.md in your folder with the details.
