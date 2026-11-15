# L (lever finder) log, disc12
12:08 UTC  Pre-written bar (brief "Lever"): >= +0.3 share points per row (uncond win/row on r2 analogue, CTR-when-shown
on r3 h3 split) at z >= 2 vs base (r3c config of r4fast), BOTH user halves positive, sign-flip control ~0, on BOTH tests
(r3 split AND r2 analogue) with the same sign; r2 on-slate rate must not drop by more than 2 pts on the changed rows.
Levers tested: (a) most-recent click expired -> cold vs 2nd click; (b) stale last click gap>G h -> cold;
(c) last click re-shown >=k times since without click -> A2 / cold; (d) cold rows skip-shown variants.
Scan over G/k is exploratory; a pass needs one pre-named setting (G=72, k=3) to clear the bar.
12:11 UTC results (out_r2.txt, out_r3.txt; script levers.py). Base = r3c rule (most recent valid click, else most-clicked not-shown).
r2 analogue base: win/row 19.16 %, on-slate 89.6 %, CTR|on 21.4 %. r3 day-2 split: only ~400 base matches (on-slate 0.06 %),
r3 logging has validity starting after feedback (no expiry test possible) and since<=2 -> r3 test powerless for a/b>48h/c/d.
(a) mr expired -> cold: r2 -1.78 (SE 0.11) both halves neg; 2nd click CTR|on 21.1 % vs cold 3.3 %. FAIL (2nd click is right).
(b) gap>72h -> cold: r2 -8.98 (SE 0.19); gap>120h -> cold -4.10 (0.14); stale (>120 h) last click still 18 % win/row. ->A2 also neg. FAIL.
    r3: gap>24h->cold CTRshown -2.08 (SE 1.05). FAIL.
(c) since>=3 -> A2: r2 win/row -0.30 (0.12) but CTR|on +0.73 (0.13); since>=10 -> A2 +0.03 (0.06). Overlaps Luka MD. FAIL bar.
(d) cold noskip -0.16 (0.03); skip>=2 -0.02 (0.03). Current skip-shown is best. FAIL.
Controls (sign-flip) all ~0. No PASS -> no ISSUE files.
