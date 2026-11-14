# PREREG — Q1 br_on_fallback (Zoro r2). Written before the patch.

Patch: SETTINGS key `br_on_fallback` (default 0). When 1 (and reoffer_recent >= 4, self.br has a pick for the row),
`Solver._ro_ranked(r)` returns [br pick, mode-2 re-offer] (re-offer dropped if equal / None) instead of [re-offer].
Flag 0: code path unchanged. `_ro_ranked` feeds every fallback path: no model, load failure, score failure (first /
later chunk), chunk still running at deadline, deadline before scoring, early tail rows while the worker loads,
and the `_rescue` path. Tail rows yielded before bestresp finished have no br (unchanged; reported).

Input note: C:/ta/data/r2in ships feedback.jsonl.gz, which solution.py does not read (events = 0). The "real round-2
input" for checks a/b/d is Franky's d_r2 (catalog/x_pred md5-identical to r2in, feedback.jsonl = zcat of the .gz,
md5 c14458ef...). Check a is also run on raw r2in.

Checks (GO config {"reoffer_recent":4,"br_mode":"rival","br_rival_thr":0.7,"tie_decay":0.95,"tie_consensus":0}):
- a PASS iff flag 0 (absent and explicit 0) output CSV is byte-identical to the unpatched copy, GO, no model, d_r2
  (and r2in raw).
- b PASS iff flag 1, GO, no model, d_r2: 75,000 rows, 0 dup, 0 off-catalogue, 0 invalid at row time, 0 missing;
  pick == br pick (dumped self.br) for EVERY row with a br pick; rows changed vs flag 0 reported (expect ~2,027).
  Rows without a br pick must equal flag 0 output.
- c PASS iff, with flag 1 and the fake model, on d_r3 (synthetic round 3): load raises, score raises (first chunk),
  score raises later, score hangs, load 70 s; each: 75,000 valid unique rows (as b) and, on every row that went the
  fallback route and has a br pick, pick == br pick. Rows scored by the model are by construction br-first already;
  I check ALL rows with a br pick equal br (model path or fallback), and report the count.
- d PASS iff wall < 60 s on d_r2 (flag 1, no model); test_solution.py logic passes against the patched copy from a
  clean C:/ta path (report if it needs model.zip).
- e Report (no pass bar; it is a safety fix): Robin harness rows_T3/T4: on rows where br pick != mode-2 pick, paired
  dLB br vs mode-2, user-bootstrap SE. This is the value per fallback firing.
