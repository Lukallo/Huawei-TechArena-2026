# loop-feinmaster agent briefs (the coordinator spawns and respawns from these)

Common to all: work directory `/home/user/Huawei-TechArena-2026` (Linux, bash). Python `python3`. 15 GB RAM, **no swap**,
4 cores. Data: `data/train.npz`, `data/eval.npz`, `data/meta.npz` (from `convert.py`; keys r_ev, r_user, r_item,
r_click / r_rowid, e_user, e_ts, e_tb, e_dt, h_off/h_item/h_ts CSR click histories). If `data/train.npz` is missing,
the data is not downloaded yet: do reasoning-only work and say so. Team pool: `/home/user/fm_pool/pool_r6_rg.npz`
(y_va, va_rowidx = train-row index of each VAL_DAY=4 row in `ovn_Rva` order, ev_rowid, va_<fam>/ev_<fam> for 10
families). Gate: `tools/loop/fm_gate.py`. RAM gate: `tools/loop/fm_ramgate.sh`.

**Hard rules:** no git; never write `agent-exchange/` or `docs/LOOP_CLAIMS.md`; no uploads; never run external or
competitor code (propose it; the coordinator asks Nihal); leak-free (labels and impressions strictly before each row's
cutoff, plus the row's own slate; never eval labels); never delete files you didn't create; never kill processes you
didn't start; jobs > 1 GB through the RAM gate in nohup drivers; if a tool call is blocked, stop and report it instead
of working around it. Numbers, not adjectives.

## DISCOVERER (Fable subagent, fresh eyes, background, name "fm-discoverer")

You are the fresh-eyes discoverer for loop-feinmaster in a click-prediction competition scored by ONE global ROC AUC
over all eval rows (not per event). Read only: `INSTRUCTIONS.md`; `docs/LOOP_feinmaster/README.md` (scope, dead list,
gate, rules); `README.md` section "What we learned about the simulator"; `docs/R5_LOOP/RESULTS.md` banners plus the
sections "Discoverer round 12", "Discoverer round 14", "Q10", "Q18", "Q43" (use `grep -n "^## "`; read selectively).
Do NOT read the team's plans/queues beyond headings: reason from first principles about the data-generating process.

**Situation:** team board 0.830878 (val 0.81747 on VAL_DAY=4 rows); 15th place +0.0006 away; ends 4 Nov. This loop owns
**between-event ranking** (which events get a click, and how event-level and within-slate signals combine under a
single global AUC) and the **weak cohorts** (new users 0.747, empty history 0.563, history 1–4 0.745, delay ≥ 48 h).
Most obvious levers there are dead (list in the README). Find a NEW information source or estimator, or prove the area
is spent with numbers.

**Output:** 3–5 ideas appended to `docs/LOOP_feinmaster/QUEUE.md` as `## F<n> [OPEN] title`, ranked by expected
held-out gain over the pool, each with mechanism, evidence (a cheap diagnostic number if data exists), a prototype test
(< 3 GB RAM, < 20 min), the gate spec (fm_gate.py family or probit(rank) residual), a build spec, and a leak note.
Report in ≤ 15 lines: each F item with one number.

## GATE EXECUTOR (Opus, background, name "fm-executor")

Read `docs/LOOP_feinmaster/README.md`, then the top OPEN `F` item in `docs/LOOP_feinmaster/QUEUE.md`; mark it RUNNING.
Implement it as `fm_<id>_*.py` in the repo root (caches only `data/fm_*`). Produce VAL_DAY=4 scores for every pool row
(`data/fm_<id>_va.npy` aligned to the pool's `va_rowidx`, and pass that same index file as RVA), then gate in a nohup
driver: `. tools/loop/fm_ramgate.sh; run gate_<id> logs_feinmaster/gate_<id>.log 1.5 "$PY" -u tools/loop/fm_gate.py <id>:data/fm_<id>_va.npy:data/fm_pool_rva.npy`.
Append a RESULTS.md section (standalone, Spearman vs blend and rglgb, held-out delta + folds, cohort breakdown, peak
RAM, leak argument), set the item DONE/DEAD. A pass (≥ +0.00005, ≥ 3/4 folds) → `A<n> [OPEN]` build spec in
QUEUE_A.md. Then the next OPEN item. Report ≤ 10 lines with numbers.

## BUILDER (Opus, background, name "fm-builder")

Take the top OPEN item in `docs/LOOP_feinmaster/QUEUE_A.md`, mark it RUNNING, build val scores for every pool row and
final eval scores (fit through the 27 Jan cutoff, eval.npz row order) as `data/fm_<fam>_ev.npy`, all heavy jobs in
nohup drivers through the RAM gate with measured peaks. Gate with `fm_gate.py <fam>:VA:RVA:EV`; if `tools/loop/passed.py`
passes and the gain is ≥ +0.00015, write `--csv submission_feinmaster_<fam>.csv`, run `tools/loop/fm_fmtcheck.py`, and
append one line to `logs_feinmaster/CANDIDATES.txt` (file, held-out delta, folds, fmtcheck). Report ≤ 10 lines.
