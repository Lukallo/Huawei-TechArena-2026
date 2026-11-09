arm means (exp. chosen rate, rounds 1-4, all worlds / seeds): A 0.2487, B1 0.2394, N1 0.2455, B2 0.2549, N2 0.2515
audience view: new-item scorer mode aud (B1) vs current default (A), market v3 chosen rate: select Δ=-0.01364 (SE 0.00051) P=0.00; confirm Δ=-0.00508 (SE 0.00034) P=0.00; full Δ=-0.00936; noise |N1-A|=0.00325 -> FAIL
audience view: new-item scorer aud + GBDT aud group (B2) vs current default (A), market v3 chosen rate: select Δ=+0.00138 (SE 0.00097) P=0.93; confirm Δ=+0.01104 (SE 0.00119) P=1.00; full Δ=+0.00621; noise |N2-A|=0.00280 -> PASS
B2 - B1 (full): Δ=+0.01557 P=1.00
  nov B1-A per round +0.0000 -0.0035 -0.0049 -0.0204; per seed -0.0291 -0.0001 -0.0002 -0.0052 -0.0065 -0.0021
  nov N1-A per round +0.0000 -0.0015 -0.0036 -0.0014; per seed -0.0070 +0.0002 +0.0000 -0.0001 -0.0028 -0.0001
  nov B2-A per round +0.0134 +0.0102 +0.0060 +0.0027; per seed +0.0012 +0.0054 +0.0002 -0.0010 +0.0367 +0.0059
  nov N2-A per round +0.0092 +0.0033 +0.0018 -0.0011; per seed +0.0064 +0.0088 -0.0002 +0.0086 -0.0020 -0.0017
  nov_drift B1-A per round +0.0000 -0.0137 -0.0178 -0.0145; per seed -0.0520 -0.0003 -0.0002 -0.0134 -0.0003 -0.0029
  nov_drift N1-A per round +0.0000 -0.0016 -0.0150 -0.0030; per seed -0.0269 +0.0004 -0.0000 -0.0022 -0.0001 -0.0004
  nov_drift B2-A per round +0.0133 +0.0040 +0.0047 -0.0046; per seed -0.0049 +0.0071 -0.0007 -0.0141 +0.0317 +0.0070
  nov_drift N2-A per round +0.0086 +0.0031 -0.0010 -0.0016; per seed -0.0002 +0.0093 -0.0016 +0.0037 +0.0045 -0.0019
share of NON-explore offers that are new items: A 0.0100, B1 0.0726, B2 0.0370, N1 0.0328, N2 0.0302
secondary: AUC on explore offers of new items with < 5 recorded plays (rounds 2-4, arm A state, realised response): n = 2105 rows, 145 positives; current scorer 0.5109, audience mode 0.5322; Δ +0.0213 (SE 0.0235, P 0.82)
cost per round (1000 requests, mean): A observe 12 ms, candidates+score+policy 544 ms; B1 observe 14 ms, candidates+score+policy 556 ms; N1 observe 14 ms, candidates+score+policy 601 ms; B2 observe 16 ms, candidates+score+policy 751 ms; N2 observe 15 ms, candidates+score+policy 660 ms
