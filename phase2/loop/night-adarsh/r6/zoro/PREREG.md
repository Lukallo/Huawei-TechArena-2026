# Zoro r6 prereg (written before running z3.py)
Frames as r5/z1: A real r2 start (cut S, rows d0-5), B1 cut d2 rows d2-4, B2 cut d3 rows d3-5, C stale cut d0 rows d3-5. Early = first 36 h of the frame's rows.
OFF = missdecay m 0.1 (= p_r3); ON = e36 (m 0.2 on early rows; = p_e36 in A); PREV = early rows: m 0.2 on misses before the current round start S, 0.1 on misses at/after S.
1-2: changed rows (ON != OFF) classed by miss era of demoted (OFF pick) / promoted (ON pick) item: pre (<R1), r1 [R1,S), r2 [S,cut); and promoted clicked in r1.
3: PREV vs OFF in all frames. Pass: A gain == e36 (identical by construction) and B1/B2 not below 0 by > 2 SE. Patch only if B tail removed.
