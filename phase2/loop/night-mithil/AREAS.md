# AREAS (Mithil's loop; board #148)
| area | status | question | notes |
|---|---|---|---|
| Blind review of PR #151 _r3_rules | DONE 08:05 (no defect; 2 GO checks) | correctness, leaks, fallback paths, missdecay vs k6, picks at defaults | Luka's ask #1 |
| Staleness/ties on top of the r3 config | TAKING 23:23 | does a tie-break / day-aware key add anything once missdecay is the warm rule? | Adarsh did these on mode 2/4 |
| In-round state + round-4 bets | TAKING 23:23 | in-round clicks -> later rows; round-4-only bets vs the gap to 6th | #132, #127 |
| Lane A on fallback rows (scorer only) | DONE 08:22 (R1 AUC PASS; points: +0.08 vs #151, -0.01 vs #152) | lane A GBDT for known users with no valid past click | Adarsh holds "what to offer" there |
| Round-4 hit-list derivation (alt_hits refinement) | DONE 08:43 (rule = #152's list; v1 tail +0.05 bet; derive_hits_r4.py) | pre-round rule for the hit list, validated r1->r2 | from round-4 fresh eyes |
