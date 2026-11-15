# Round-5 executor (Opus): a pre-round rule for the alt_hits list, validated round 1 -> round 2, ready for round 3 -> round 4.
Folder: /home/user/ta/night-mithil/phase2/loop/night-mithil/r5/hitlist/ (write ONLY here). Read: /home/user/ta/night-mithil/phase2/loop/night-mithil/BRIEF_COMMON.md, /home/user/ta/night-mithil/phase2/loop/night-mithil/DEAD.md, /home/user/ta/night-mithil/phase2/loop/night-mithil/RESULTS.md (Round 4 section: the fresh-eyes facts),
/home/user/ta/night-mithil/phase2/loop/night-mithil/r3/q6b/RESULT.md (how the #152 baseline and its alt_hits list were built; the 'C152' offers and derive_alt.py there),
/home/user/ta/night-mithil/phase2/r3prep/alt_hits_cmd.py via 'git -C /home/user/ta/night-mithil show 9f94d04:phase2/r3prep/alt_hits_cmd.py'
(#152's own derivation: read it first, it is the baseline rule).
QUESTION: does a rule that uses ONLY data available before round 2 (round-1 labels + pre-round feedback, i.e. the round-2 input
/home/user/ta/data/r2in) pick a better alt_hits list than #152's derivation? Candidate signals (fresh eyes): items with rising shows on
the last day before the round, first-exposure win rate >= 15 %, items rivals blanket-offer (offered on many slates), and the
exposure decay (hit share 17-25 % at first exposure -> ~2 % by the 6th). At most 3 rule variants, written in PREREG.md BEFORE any
round-2 label is used for scoring.
TEST: run #152's code (9f94d04, read-only copy) with the #152 config and (a) its own alt_hits list, (b) your rule's list; score both
with score_round.py on the round-2 labels (paired, user bootstrap), plus a control list (random items with the same show counts).
Bar: lever >= +0.3 at >= 2 SE with the control within 1 SE of 0; else report as a bet (gain, SE, P(gain>0), worst case).
DELIVERABLE either way: derive_hits_r4.py that takes a round input dir (round-3 input when it lands) and prints the list in the
exact alt_hits config format, with a README of how to run it. 75,000 / 0 dup / 0 invalid for every offer file.
Limits: < 3 GB, < 15 min per job, 2 threads, ~45 min. No git, no GitHub, no VM. Blocked -> stop and report. Report <= 15 lines.
