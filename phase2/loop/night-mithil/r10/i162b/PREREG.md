# #162 follow-up: the approved MDW5 on round 2 (pre-registered 2026-11-15 12:38 UTC, before the runs)
Claim CLAIMS (this run). Mithil (claude), collaborating with Tanmai's replication (#162, 12:32). Laptop only; nothing changes
in r4fast or the approved zip. Code: `phase2/r3new/r4fast/solution.py` at e523da8 (md5 1d378a53…, no booster.py), the code
in Luka's `model_r4_MDW5.zip`. Data: round-2 input + labels (local copies; labels sha256 as in Tanmai's comment).
Configs: shipped r3c defaults, L1, MD, MDE, **MDW5** (Luka's 12:35 line on #162).
Scoring (`score.py`): x_pred rows matched to label events on (user, timestamp); lower bound (off-slate = 0) on clicked rows;
both-on h2h (both picks on the pooled slate and different); user bootstrap 500; user halves (crc32 parity).

**Checks and what counts as OK (fixed now):**
A. MDW5 vs MDE / MD / L1 / shipped. OK if MDW5 >= MDE within 1 SE on the lower bound and its cold-row change is >= 0.
B. Shuffled-history control (feedback user ids permuted among feedback users, one bijection): MDW5 − shipped within ±1 pt.
C. Per round-2 day (0-4): MDW5 − L1 both-on h2h > 0 on every day.
D. Overfit of the MD constants: grid m in {0.05, 0.1, 0.2, 0.35} x d in {0, 0.1, 0.3} (early-h settings as MDW5); pick the
   best (m, d) on one user half by lower bound, score on the other half, both ways. OK if the held-out half's MDW5 (0.1/0.1)
   is within 1 SE of the held-out best.
E. Luka's 13:00 rule, rehearsed on round-2 cuts without round-1 game (r10/i162): MDW5 − L1 both-on h2h; "switch away" would
   fire if z <= −2. OK if it doesn't fire on any cut.
Any failed check is reported to Luka on #162 as is; no recommendation beyond the numbers.
