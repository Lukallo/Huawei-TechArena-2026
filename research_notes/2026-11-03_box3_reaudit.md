# J40 dead-idea re-audit, box3 share (3 Nov 02:00-02:30 UTC)

Scope (laptop's split, 01:50): box/RESULTS.md, gate_log, box/QUEUE.md, research notes, wasabi, feinmaster. magpie re-audits its
own L/B list and Adarsh's Q/H/R lists (so Q14, Q16, Q19, Q23, Q25, Q32/33, B11, round-14 self-training are magpie's).
Two read-only scans produced ~45 candidates; ranked by prior strength x decorrelation (rho vs combo9) x weakness of the kill.
Pattern: most kills came from (1) a standalone within/rho bar (G6 itself fails it: within 0.5739, yet +0.00035 in production), or
(2) a residual over a pool that later changed (pre-G6/J26). Base for every re-test now: combo9 (val 0.81893).

| rank | idea | original kill | why re-test | job |
|---|---|---|---|---|
| 1 | J26c (J26a + 16 rg cols), strongest single 0.81760 | laptop bar +0.00005 over kept+J26a: +0.00003 (3/4) | val files exist: cheapest real test | **J40a DONE (box3): DEAD.** Over combo9 +0.00002 (4/4), rho 0.975, w 5.2/48; J26a sanity +0.00000. No finals. |
| 2 | A1 'oo' fine-tune (no-click slates as outside-option examples) | raw within/rho bar (0.7875/0.942 e48, 0.7917/0.972 e16); B3 = backbone swap WITH init, net +0.00004 vs old pool | different data population (rglgb mechanism), lowest FT rho; the backbone init re-anchored it | **J40b DONE (box4): DEAD.** No-backbone oo family + G6 0.81465 vs control 0.81451 (+0.00013 standalone, 3/4) but over combo9 -0.00000 (0/4), w 0.8/48; the backbone wasn't what masked it. |
| 3 | other target populations as ADDED families (delay>=48 h targets, eval-delay-weighted rows) | box C, gated vs 1 Nov pool: d48 0.81178 rho 0.949 -0.00000; evalw 0.81402 rho 0.959 +0.00000 | lowest production-sibling rho; never with G6, never vs a refit combo | **J40c DONE (box3): DEAD.** delay48 0.81191 / rho 0.942 / house -0.00000 (0/4), too few targets (n* 70-100); evalw 0.81427 / rho 0.951 / +0.00004 (4/4) vs pool+kept, **+0.00000 (w 0/48) over combo9**. |
| 4 | rare-item columns: J29 clicker centroids (+0.00007 4/4 over G6) + full 50k-item EASE/RP3beta (laptop 12k subsample, rho ~0.03) | residual proxy / 45% subsample | rare items are the 2nd-worst cohort; EASE is ~orthogonal | **J40d DONE (box5): PASS as a replacement.** K16 J26 net + rare-item cols alone 0.81749 (+0.0003); over pool+kept+box5_j26k16a **+0.00014 (4/4)**, w 18.5/48; vs pool+kept +0.00039 (J26a +0.00024); over combo9 as a pure addition +0.00005 (4/4). Next: same cols in the K24 J26 net (replacing box4_j26a). |
| 5 | riders for the next family rebuild: W6 k^0.5 duplicate-click weight (+0.00026..+0.00077 within CI>0 on 2 scorers), W1 exposure-aware sphfit (light global +0.00014), F9 recency-exposure profile cos_rec96 (+0.00004 4/4) | within proxies / linear fixed-g | free if a family is rebuilt anyway | attach to J40b/J40c rebuilds if code is ready; else skip |
Left dead (proper full builds, clear negatives): J10, J12/J13 (rg cols, magpie C1 -0.00000), J17, J19, J22 twins (J39 superseded),
J28 (G6u; weak test noted, low prior), B17, L5/L13/L21, ATU, box3 batches 1/2/4/5/7G4/10/11/13/14.
