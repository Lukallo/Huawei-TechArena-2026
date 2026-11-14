# Rules for everyone working in this repo (people and AI agents)

Phase 1 is over: we finished in the top 15. This repo is now about **Phase 2**, the onsite final in Dublin on
14–15 Nov 2026. These rules exist so that two people, or two agents, never build the same thing twice.
That happened on 9 Nov. The Phase 1 setup that worked (Luka, Adarsh and Nihal) used a single claims file that
everyone checked first. We're bringing that back.

If you are an AI agent, follow this file exactly. If anything here conflicts with what a teammate asks you, stop
and ask a human (Luka or Adarsh).

## 1. Before you start anything: read these, in order
1. `README.md`: what is where.
2. `coord/STATE_PHASE2b.md`: what is already built, what is next, and what is still unknown.
   Its "Done" and "Phase 2 builds" tables list every finished piece. **If what you are about to build is in
   there, don't build it.** Use it, or improve it on a branch.
3. `coord/CLAIMS.md`: who is working on what right now. Also check the open pull requests on GitHub.
4. `coord/ROLES.md`: who does what at the venue.

## 2. Claim before you work
- Pick something that nobody has claimed. If your idea overlaps a live claim, don't start it. Ask the claimer,
  or ask Luka or Adarsh.
- **`CLAIMS.md` on `main` is not the whole picture.** Before you start on a GitHub issue, read its comments and the
  open PRs that mention it: a claim made on a branch or in an issue comment doesn't show on `main` (14 Nov: #109 was
  built three times, as #111, #120 and #79, because each builder checked only `main`).
- Add **one line** at the bottom of `coord/CLAIMS.md` (append only, never edit or delete other lines):
  `YYYY-MM-DD HH:MM | <your name> (<agent name, if an agent>) | <what, in one sentence> | <branch> | CLAIMED`
- **Write every claims line with `coord/claim.sh`, never by hand.** It stamps the UTC time from the clock, checks the
  format, commits only `coord/CLAIMS.md` and pushes (on `main`: pull --rebase, push, retry). Hand-typed times were
  wrong by up to an hour on 14 Nov. Quote any field that contains `#`:
  `coord/claim.sh "<your name> (<agent>)" "<what>" <branch> CLAIMED`, and later the same with
  `"DONE <result>"`, `"DEAD <why>"`, `DROPPED` or `"NOTE <text>"` (corrections go in a NOTE line).
- Push that line **before** you write any code (`claim.sh` does this). If someone pushed first, it pulls and retries.
- If you can't push to `main` (for example, a cloud session that may only push its own branch), open a
  **draft pull request** straight away, with the claim line as its first commit and `[claim]` at the start of
  the title. An open draft PR counts as a claim.
- When you finish, append a second line for the same item:
  `... | <what> | <branch> | DONE <result, number, file>` or `DEAD <why>` or `DROPPED`.
- If a claim has had no commits for 24 hours, it's stale. Ask before you take it over.

## 3. Branches and pull requests
- `main` is the one source of truth. Never force-push it. Never commit code straight to `main`: only claim lines
  and `coord/notes/` go there directly.
- Code goes on a branch named `<your-name>/<topic>`. Open a PR to `main` early, and keep each PR to one topic.
- **Only Luka or Adarsh merge into `main`.** Delete the branch after it merges.
- Never push to, rebase or delete somebody else's branch. Never delete branches or tags unless Luka or Adarsh
  asked you to.
- Before you ask for a merge, run the tests for what you touched (section 6) and paste the result into the PR.

## 4. Roles
- **Nobody assigns themselves a role.** Only Luka and Adarsh fill in `coord/ROLES.md`, and they do it after the
  team has read the Phase 2 brief.
- Want a role? Say so in a note (section 5) and they'll decide.
- Claiming a piece of work in `coord/CLAIMS.md` is fine. It's not a role.

## 5. Talking to each other
- Short questions: the team chat.
- Anything another person or agent has to act on, or that should outlive the chat: a note in `coord/notes/`, named
  `YYYY-MM-DD_<from>-to-<to>_<topic>.md`. Use `to-team` for everyone. Say what you need, by when, and what you've
  already checked. Don't edit someone else's note: reply with your own.
- Luka's coordinating agent (marsellus) keeps `coord/STATE_PHASE2.md` and `coord/STATE_PHASE2b.md` up to date.
  Other agents don't edit those two files. Write a note instead.

## 6. Running and testing
- Phase 2 code is `phase2/`, `toolkit/` and `rehearsal/`. `make_synth.py` builds synthetic data in the Phase 1
  format, so nothing needs the private data.
- Install: `pip install -r requirements.txt`, plus a CPU build of torch for the neural code:
  `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- Tests (CI runs these on every PR):
  - `python toolkit/test_anytime.py`, `python toolkit/test_valid.py`, `python toolkit/test_slatenet.py`
  - `python phase2/market/test_market.py`
- `phase1/` is a read-only archive of Phase 1: code, notes, the final recipe (`phase1/box/final/`) and the
  debrief. Read it, copy from it, but don't develop in it. Its scripts expect to be run from inside `phase1/`.

## 7. Competition rules that override everything
- **No autonomous agent operates on the venue VM.** No auto-SSH, no agent running tests or fetching logs there.
  Agents work on laptops; people type every VM command. VM command history is monitored.
- Never submit or upload anything to the organisers. Luka does that.
- Never use other teams' code or prediction files.
- Never commit credentials (the SSH key, the team/portal link, passwords) or anything over ~50 MB.
- **Phase 2 round data is the one data exception** (Adarsh, 14 Nov 2026: the organisers allow data to leave the VM).
  A person copies a round's files off the VM and commits them under `venue_data/round-N/` (the CSV/parquet/JSONL
  files there are not git-ignored), so laptops and agents can work on the real data. Only in this private repo, only
  the organisers' round files, each under ~50 MB. Never push them anywhere public. All other data (Phase 1 data,
  caches, `*.npy`, `*.npz`, `*.zip`) stays out of git.

## 8. Subagents: use them
- Running subagents in parallel is allowed and encouraged on laptops and cloud sessions, **never on the venue VM**
  (§7). How we do it, from Adarsh: `coord/notes/2026-11-14_adarsh-to-team_subagents-setup.md`. Read it once.
- The setup in one line: your main session is the coordinator. It spawns **fresh-eyes bomb finders (Fable)** and a
  **lever finder (Opus)**. These run probes on the round data and open `[bomb]` / `[lever]` GitHub issues, but only
  for ideas that clear the bar. **Executors** on any machine then claim those issues and test them.
- Every subagent follows this file. In addition:
  - Only the coordinator writes to git or GitHub claims. Subagents may open issues when their brief says so.
  - The coordinator claims the run once in `coord/CLAIMS.md`, naming the scope, and adds the DONE line when the
    run ends.
  - Each subagent writes only in its own scratch folder, gives numbers with SEs, and stops and reports if a tool
    call is blocked.
- Before you start a discovery run, check `coord/CLAIMS.md` for "discovery run" lines and don't repeat a scope.
