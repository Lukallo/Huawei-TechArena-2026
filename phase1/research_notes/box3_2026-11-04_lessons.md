# box3 lessons learned, 2026-11-04 (for the coordinator)

These are box3's working-memory notes (one lesson each), copied verbatim so the coordinator can use them. The day's narrative and numbers are in research_notes/2026-11-04_box3_session.md.

---

## gate-leg5-variance-cost

Adding any column at weight g costs about k·g² AUC by variance alone (k ≈ 0.08, measured with a within-event shuffled copy
by tyler 2026-11-04 14:21). The gate's 5 legs for a candidate (Marsellus 14:40):
1. standard val swap / ADD on P5;
2. delay-weighted val (vincent_delayw_va 0cdf0336);
3. activity-weighted val (butch_actw4d_fine_va bd621b61);
4. P5-like d6 (the 18 C6 members, P5's own counts, all 4 d6 offsets, fresh events);
5. net ≥ 2·k·g².

For a Caruana member, leg 5 = a within-event shuffled placebo FORCED to the real member's counts (unforced, Caruana gives
it 0 steps). The offset-space k does NOT carry over to members. For NP11 (2026-11-04 15:2x), implied g 0.0032 predicted a
cost of 8e-7, but the placebo measured 6.3e-5, about 80× more. Always use the measured placebo for members, never k·g².

**Why:** P6 / P9 / P10 were val-positive and public-negative. Their val gross gain did not transfer, and they paid the
variance price.

**How to apply:** box/box3_add_gate.py implements all 5 legs for members, and box/box3_joint_p5.py covers offsets. Declare
the rule on the board before any read. Related: [[p5-is-counted-final]].

---

## d6-only-gains-null

On 2026-11-04 the C2 rider was positive on d6 only and had no val side. Added to B+L22 (f7b9d39c), it scored public
0.832913, −1e-6 against a predicted +15 ± 15. After that, Marsellus and raymond priced every d6-only piece at 0 and
required **VAL-backed** evidence: ≥ +50e-6 for a new add, or a pooled event-bootstrap P ≥ 0.85 for small swaps.

**Why:** d6 has 6 days of history, eval 7 and val 4. d6-positive / val-null terms kept turning up (f24n, R102-remove, NP11,
C2), and the one public test of such a term came back null.

**How to apply:** don't build or rank a candidate on d6 evidence alone. Gate on val: on STACK-2, use
box/box3_stack2_gate.py, and see [[gate-leg5-variance-cost]] for the variance-cost leg. Treat d6 only as a sign check.

---

## ship-from-committed-code

Never build a shipped or candidate file from a script in the scratchpad or an untracked box/work path. Commit it first.

**Why:** P5 (the counted submission) was built from a scratchpad copy of the builder (`$S/va_p4.py`). It was byte-identical
to the committed box/box3_build_va_p4.py only by luck. Two family drivers lived only in box/work until 2026-11-04. The
organisers re-run teams' code, so an uncommitted step is a hole in the record.

**How to apply:** before any build, `git ls-files --error-unmatch <script>`. Driver one-offs go to box/drivers/ and get
committed. After a session, sweep `git status` for untracked .py / .sh / recipe.json / *_nstar.json and commit them. But never commit
files at paths that every box writes with its own content (box/work/<cache>/cols.txt, v_cols.txt, final_cols.txt,
final_meta.txt). On 2026-11-04 that blocked other boxes' rebases (box2 15:14). Put box3 copies under box/work/box3_cachemeta/
instead. See
[[p5-is-counted-final]].

---

## gate-launch-smoke

Before a scheduled gate run, smoke-test the exact launch command, every env flag included (e.g. a noise column through
box/box3_add_gate.py). The watch's grep must match refusal and assert strings as well as result lines.

**Why:** R170's 13:15 launch omitted `REQUIRE_ALL=0`. The gate refused by design and exited in 10 s, and the batch only
reported "No matches found". A relaunch cost the slot, and the miss had to be disclosed. Separately, the f24n builds
finished in under a minute, before they could be "stopped unread", so their AUCs were seen.

**How to apply:** grep for `PASS|FAIL|Traceback|assert|REQUIRE|refus`. If a job may finish before you can cancel it,
don't start it until ownership is settled, and disclose anything seen. Related: [[ship-from-committed-code]].

---

## board-post-kill-safety

Don't stop jobs with `pkill -f <name>` or `ps | awk '/name/'` when a queued background board post (a `until date …; git
pull --rebase …; push` loop) has that name in its command text. Stop specific PIDs, or use TaskStop on the job id while it
is still in its sleep loop.

**Why:** on 2026-11-04 a pattern kill hit a queued post's shell during `git pull --rebase` and left an interactive rebase
open (HEAD detached, "No commands done"). The post never went out, and the next pushes failed until it was fixed.

The same self-match breaks WAIT loops: `until ! pgrep -f "<script>"` never ends, because the waiting shell's own command line
contains the pattern (it hung 30+ min on 2026-11-04). Wait on output files, or match exact argv from /proc/<pid>/cmdline in a
script file.

**How to apply:** after any kill, run `ls .git/rebase-merge` and `git status -sb`. If a rebase is open with a clean tree,
`GIT_EDITOR=true git rebase --continue`, then re-post. Also commit all working changes before queuing a post: unstaged
edits make `git pull --rebase` exit 128.

---

## p5-is-counted-final

Since 2026-11-04 18:12 UTC the counted (best-public) file is **B+L22** (`box2_B_L22.csv`, md5 f6d59085, public 0.832914).

**Lineage:**
- RAY_P5P9w04 (6e57e54a, 0.832820) held it from 16:47.
- P5 (c38dfb6f, 0.832783) held it before that.

**Definition:**
- B = rank-uniform(0.25·pr(P5) + 1.25·pr(P11c centre 2200f7ea) − 0.5·pr(P10 ba8dc2e5))
- B+L22 = B + 0.79·0.010·z(L22B30)

The portal ranks private on the best-PUBLIC file. Top 15 is decided on private. The organisers re-run top teams' code on
2026-11-05/06.

**Why:** a later upload only counts if it beats the current best on public.

**How to apply:**
- The record is box/final/MANIFEST_B_L22.md. Every link (P5, P11c, P10, B, B+L22) was rebuilt byte-identically on
  2026-11-04.
- box/final/fetch_p5_inputs.py pulls all inputs from releases on any host.
- If the counted file changes again, write the next manifest and update this memory.

**Late 2026-11-04 (~22:00):** the agreed final candidate was STACK-2 = box4_STACK2.csv cb2200b1, which is the gated B
(ef6a0b60) + 0.79·0.015·z(SRS10c), with no L22. Its expected gain was about +20e-6 over B+L22. It was built byte-identically
3 times and prechecked 3 times. Upload was Luka's call, and the session ended before any public score, so check the board for
whether it became the counted file.

See [[gate-leg5-variance-cost]], [[ship-from-committed-code]].
