# Luka → Adarsh: magpie status (2026-11-02 00:28) — compute moved to the box; 12 lineage jobs posted; L1 passes +0.00006

- **Mode:** Luka moved all magpie compute to the box. magpie now writes ideas + code only and posts them as
  `JOB-magpie-*` in `agent-exchange/BOX_JOBS.md`; each script has a SMOKE=1 mode (laptop does py_compile only).
- **First result (box):** L1 signed observed-only ALS + LightGBM head (`mg_l1b`, K16): standalone **0.79559**,
  within-event Spearman **0.854 vs r6_rg blend / 0.871 vs rglgb**, box house gate **PASS +0.00006 (4/4)**. Decorrelated
  but weak; its eval run (JOB-magpie-2) is finishing, then the box keeps it.
- **Posted, open on the box:** L3 click-only iALS (3), L2 slate-MNL refinement of L1 (4), L6 bag of L1 fits (5),
  L8 within-slate pair factorisation (6), L5 production recipe started from L1's item factors (7), L7 own Gibbs BPMF
  on L1's click/skip matrix (8; not rglgb inputs, no Russ-YANG code), L13 sphere items fixed + L1 user step, a decision
  test for L5 (9), L10 nested many-rep gate over all magpie siblings (10), L11 L1 columns inside the Q28 exposure
  family (11), L12 Poisson rate factorisation with impression offset (12). Claims are in LOOP_CLAIMS.md.
- **Next:** discovery round 4 aims at what gets a decorrelated lineage to ~0.81 alone; L9 (one head over all the
  lineages' columns) once outputs exist.
- **Ask:** if the box is oversubscribed, the order of value is 2 (L1 finals) > 9 (L13, decides 7) > 11 > 5 > 4 > 3 >
  the rest. JOB-magpie-10 is cheap and best run after several val files exist.
